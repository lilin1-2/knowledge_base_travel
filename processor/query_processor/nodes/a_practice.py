import json
from typing import Dict, List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from config.milvus_config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.item_name_confirm import (
    ITEM_NAME_EXTRACT_SYSTEM_PROMPT,
    ITEM_NAME_EXTRACT_TEMPLATE,
)
from processor.query_processor.state import QueryGraphState
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import create_hybrid_search_requests, get_milvus_client, hybrid_search
from utils.mongo_history_utils import get_recent_messages, save_chat_message


class NodeItemNameConfirm(NodeBase):
    """
    节点功能：确认用户问题中的核心商品名称。

    八个步骤：
        1. 校验入参：session_id / original_query 不能为空
        2. 从 Mongo 取该会话最近 10 条历史（给 LLM 做指代消解）
        3. 先把用户这句话存进 Mongo，拿到 message_id（step8 用它更新同一条）
        4. 调 LLM：抽商品名 + 改写用户问题
        5. 抽到的名字去 kb_item_names 做混合检索，拿官方名候选（带分数）
        6. 分数 → 三种结论：确认 / 澄清 / 查无
        7. 三种结论 → (item_names, answer)，answer 非空会让主图短路到 g
        8. 回填 Mongo：只更新本轮那一条，不动历史

    「三分」是这个节点的核心，不是有/没有两值：
        确认  → 把官方名写进 state["item_names"]，下游 b/c/d 用它过滤集合
        澄清  → 反问答「您是要问 A 还是 B」，主图短路到 g 直接输出
        查无  → 直接说没找到，别让下游硬编一个答案

    阈值（CONFIRM_SCORE 等）按本机 kb_item_names 的实测分数校准，别照搬 0.8。
    """

    name: str = "node_item_name_confirm"

    # 三分阈值：实测「华为MateBookB5」top1=0.7826、top2=0.5581（gap 0.22）
    CONFIRM_SCORE: float = 0.65  # 到这个分且领先足够 → 确认
    CONFIRM_GAP: float = 0.10  # 领先第二名不到这个数 → 别自信，转澄清
    CLARIFY_SCORE: float = 0.55  # 到这一档 → 值得反问一句
    MAX_OPTIONS: int = 2  # 反问时最多列几个，列多了用户更懵
    # 字面校验：语义分再高，字面对不上也不能硬认
    # （"迅饶网关" 对着 "H3CLA2608室内无线网关" 只有 0.5，是同品类不是同一型号）
    LITERAL_RATIO: float = 0.6  # 抽取名与库名的最长公共子串占比下限
    HIGH_SCORE: float = 0.85  # 分数高到这一档，允许纯语义命中（别名/口语说法）
    OPTION_GAP: float = 0.05  # 反问时只列「和 top1 差不到这个数」的候选，差太多是陪跑

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """
        print(f"{self.name} is running ...")

        # step1：校验入参，返回能直接用的两个值
        session_id, original_query = self._step_1_validate_inputs(state)

        # step2：取历史，给 LLM 做指代消解用
        history = self._step_2_get_history(session_id)

        # step3：先落库，拿到 message_id（后面 step8 要用它更新同一条）
        message_id = self._step_3_save_user_message(session_id, original_query)

        # step4：LLM 抽商品名 + 改写问题
        extract_res = self._step_4_extract_info(history, original_query)

        # 归一化：入库侧的名字都删掉了空格（BrotherHAK180 / HUAWEIMateBookB5-330 /
        # LangChainvsLangGraph），查询侧必须同样处理，否则稀疏向量的关键词对不上
        item_names = [name.replace(" ", "") for name in extract_res.get("item_names", [])]

        # step5：每个意图去 kb_item_names 找官方名（拿到带分数的候选）
        search_results = self._step_5_vectorize_and_query(item_names)

        print(f"[{self.name}] 抽取到的商品名：{item_names}")
        print(
            f"[{self.name}] 改写后的问题："
            f"{extract_res.get('rewritten_query', original_query)}"
        )
        for result in search_results:
            hits = [(hit["item_name"], round(hit["score"], 4)) for hit in result["hits"]]
            print(f"[{self.name}] 意图[{result['intent']}] 命中的官方名：{hits}")

        # step6：分数 → 确认 / 澄清 / 查无
        align_result = self._step_6_align_item_names(search_results)

        # step7：结论 → (最终 item_names, answer)
        final_item_names, answer = self._step_7_check_confirmation(align_result)

        # 写回 state：item_names 用「确认后的官方名」，下游 b/c/d 拿它过滤集合
        state["message_id"] = message_id
        state["history"] = history
        state["rewritten_query"] = extract_res.get("rewritten_query", original_query)
        state["item_names"] = final_item_names
        state["answer"] = answer
        print(
            f"[{self.name}] 最终结论："
            f"item_names={final_item_names} answer={answer!r}"
        )

        # step8：回填 Mongo（只动本轮这一条）
        self._step_8_write_history(
            session_id=session_id,
            message_id=message_id,
            original_query=original_query,
            rewritten_query=state["rewritten_query"],
            item_names=final_item_names,
            answer=answer,
        )

        return state

    def _step_1_validate_inputs(self, state: QueryGraphState) -> Tuple[str, str]:
        """
        校验入参：两个字段都不能为空，返回 (session_id, original_query)。

        session_id 统一转成 str：state 里声明是 str，但主图示例传的是 123(int)，
        不转的话去 Mongo 查历史会「查不到但不报错」，最难排查。
        """
        session_id = state.get("session_id")
        original_query = state.get("original_query")

        if not session_id:
            raise ValueError("会话 ID 不能为空，请传入 session_id")
        if not original_query:
            raise ValueError("原始问题不能为空，请传入 original_query")

        return str(session_id), str(original_query)

    #获取上下文，为step4的LLM提供理解当前问题所需亚奥的信息
    def _step_2_get_history(self, session_id: str) -> List[Dict]:
        """
        取该会话最近 10 条历史（按 ts 升序，旧→新）。
        查不到时返回 []，不会抛异常。
        """
        #根据session-id，从MongoDB中获取最近的历史消息
        history = get_recent_messages(session_id)
        print(f"[{self.name}] 读取历史消息 {len(history)} 条")
        #将获取到的历史消息返回给process（）,Step 4 调用 LLM 时，就会使用这些历史消息
        return history

    def _step_3_save_user_message(self, session_id: str, original_query: str) -> str:
        """
        把用户这句话存进 Mongo，返回新文档的 _id 字符串。
        传 message_id=None 是「新增」；有值才是「更新」，所以这里只存一次。
        """
        message_id = save_chat_message(
            session_id=session_id,  #当前会话id
            role="user",            #消息发送者user
            text=original_query,    #用户发送的原始问题
        )
        print(f"[{self.name}] 用户消息已保存，message_id={message_id}")
       #拿这个id，后面的step8还需要更新这条消息
        #为了后续 Step 8 能通过这个 ID 找到原来的消息，并更新处理结果
        return message_id

    def _step_4_extract_info(self, history: List[Dict], original_query: str) -> Dict:
        """
        把「历史 + 当前问题」丢给 LLM，拿回 {"item_names": [...], "rewritten_query": "..."}。

        json_mode=True 让模型只输出 JSON，省掉正则解析。
        模型漏字段时补默认值，比抛异常好：空列表 → step5 跳过；无改写 → 用原问题。
        """
        # 历史拼成 "role:content\n" 文本，模型靠 user:/assistant: 前缀区分谁说的
        #创建一个空字符串，把多条历史消息拼接成一段完整的文本
        history_text = ""
        for message in history:
        # +=：表示在原来的字符串后面继续追加内容
            history_text += f"{message.get('role')}:{message.get('text')}\n"

        #创建LLM客户端，使用JSON，让返回的数据更加规范，方便python处理
        client = get_llm_client(json_mode=True)
        messages = [
            #系统消息：告诉LLM你是谁、你需要完成什么任务、应该遵守什么规则
            SystemMessage(content=ITEM_NAME_EXTRACT_SYSTEM_PROMPT),
            #SystemMessage 负责规定任务和规则，HumanMessage 负责提供历史对话和当前问题
            #用户消息：用于传递本次任务的具体内容，也就是让 LLM 根据历史上下文和当前问题，完成商品名称提取
            HumanMessage(
            #.format（）把变量里的实际内容填入模板中的对应位置也就是ITEM_NAME_EXTRACT_TEMPLATE中
                content=ITEM_NAME_EXTRACT_TEMPLATE.format(
                    history_text=history_text,
                    query=original_query,
                )
            ),
        ]
        #把准备好的消息发送给大模型，让它处理，然后拿回模型的回答
        response = client.invoke(messages)
        print(f"[{self.name}] LLM 原始返回的数据：{response.content}")

        try:
        #json.loads(),将JSON字符串转换成python数据类型（字典）
            result = json.loads(response.content)
        except json.JSONDecodeError as e:
            # 模型没按 JSON 返回时直接报错，别静默吞掉（否则后面全是空结果）
            raise ValueError(f"LLM 返回的不是合法 JSON：{response.content!r}") from e

        # 双保险：字段缺失就补默认值
        if not isinstance(result.get("item_names"), list):
            result["item_names"] = []
        if not result.get("rewritten_query"):
            result["rewritten_query"] = original_query
        #item_names = result.get("item_names", [])
        #rewritten_query = result.get("rewritten_query", "")

        return result

    #把用户提取出来的商品名称转换成向量，然后去 Milvus 中搜索，找到最接近的官方商品名称
    def _step_5_vectorize_and_query(self, item_names: List[str]) -> List[Dict]:
        """
        每个意图名去 kb_item_names 做混合检索，返回：
            [{"intent": "华为MateBookB5", "hits": [{"item_name": "...", "score": 0.62}, ...]}, ...]

        为什么是混合检索：稠密看语义、稀疏看关键词，加权 8:2（找名字偏语义）。
        norm_score=True 先归一化再加权，否则 COSINE(0~1) 和 IP(0~50) 量级不同，权重形同虚设。
        """
        if item_names is None:
            print(f"[{self.name}] 未识别到商品名，跳过向量检索")
            return []

        # 一次把整批名字编码完，比逐个编码省事
        #generate_embeddings（）把商品名称转换成计算机可以用于检索的向量数据
        #把商品名称转换成稠密和稀疏向量
        embeddings = generate_embeddings(item_names)
        #获取milvus客户端
        client = get_milvus_client()
        #获取 Milvus 中商品名称对应的集合名称
        collection_name = milvus_config.item_name_collection

        results: List[Dict] = []
        #index:商品名称前面的序号，ident：商品名称，enumerate：默认从0开始计数
        for index, intent in enumerate(item_names):
        #创建混合检索请求,
            requests = create_hybrid_search_requests(
                #从embeddings字典中，取出当前商品名称对应的稠密向量
                dense_vector=embeddings["dense"][index],
                #从字典中取出当前商品名称对应的稀疏向量
                sparse_vector=embeddings["sparse"][index],
                limit=5,  # 稠密检索和稀疏检索各自最多每一路各取 5条候选结果
            )
            search_res = hybrid_search(
                client=client,
                collection_name=collection_name,
                reqs=requests,
                #决定两路检索分数融合时的权重
                ranker_weights=(0.8, 0.2),  # 稠密 0.8 / 稀疏 0.2
                #先把不同检索方式产生的分数进行归一化，让他们处于更适合比较的范围，在进行加权融合
                norm_score=True,
                limit=5,  # 两路结果融合后，最终最多保留 5条
                #只返回商品名称，不需要其他字段
                output_fields=["item_name"],
            )

            hits: List[Dict] = []
            # hybrid_search 失败时返回 None，不判会 None[0] 直接 TypeError
            if search_res:
                for hit in search_res[0]:
                    #
                    hits.append(
                        {   #hit["entity"]:先拿到内部的商品信息字典
                            #["item_name"]:再从里面拿到商品名称
                            "item_name": hit["entity"]["item_name"],
                            "score": hit["distance"],
                        }
                    )
            #把意图及其检索结果放在一起
            results.append({"intent": intent, "hits": hits})
#商品名-生成向量-Milvus混合检索-整理商品名称和分数-返回结果
        #最终返回包含几个字典的列表，每个字典对应一个意图及其检索结果
        return results

    @staticmethod
    #计算用户提取出来的商品名称，与知识库官方商品名称之间的字面相似程度
    def _literal_ratio(extracted: str, official: str) -> float:
        """
        抽取名和库名的「字面覆盖度」= 最长公共子串长度 / 抽取名长度。

        为什么必须有这一步：向量分数只说明「语义像」。实测里
        "迅饶网关" 和 "H3CLA2608室内无线网关" 能到 0.72（共享"网关"两个字），
        照着分数判就会把用户问的 A 型号答成 B 型号。而真正的命中，
        字面一定重合得多：

            华为MateBookB5  vs HUAWEIMateBookB5-330   → 11/13 ≈ 0.85  ✓
            迅饶网关        vs H3CLA2608室内无线网关   → 2/4  = 0.50  ✗

        纯语义命中留给 HIGH_SCORE 兜底（比如用户说"华为本"，库名里没有这两个字）。
        """
        #.replace(),删除字符串中的普通空格。.lower():把英文字母统一转换成小写
        left = (extracted or "").replace(" ", "").lower()
        right = (official or "").replace(" ", "").lower()
        if not left:
            return 0.0

        # 动态规划求最长公共子串（注意是「子串」不是「子序列」）
        previous = [0] * (len(right) + 1)
        best = 0
        for left_char in left:
            current = [0] * (len(right) + 1)
            for index, right_char in enumerate(right, start=1):
                if left_char == right_char:
                    current[index] = previous[index - 1] + 1
                    if current[index] > best:
                        best = current[index]
            previous = current
        return best / len(left)

    def _step_6_align_item_names(self, search_results: List[Dict]) -> Dict:
        """
        把 step5 的原始命中变成三种结论：确认 / 需要澄清 / 没这个商品。

        判定不能只看 top1 的绝对分，还要看「领先第二名多少」：
            0.78 对 0.56（gap 0.22）→ 就是它
            0.62 对 0.61（gap 0.01）→ 两个都像，该让用户选
        规则：
            确认：top1 >= CONFIRM_SCORE 且 gap >= CONFIRM_GAP
            澄清：top1 >= CLARIFY_SCORE（只列前 MAX_OPTIONS 个）
            查无：其余

        返回 {"confirmed_item_names": [...], "options": [...], "decisions": [...]}
        decisions 只为日志/调试，不写进 state。
        """
        confirmed: List[str] = []
        options: List[str] = []
        decisions: List[Dict] = []

        for result in search_results:
            intent = result["intent"]
            # 防御式排序：不假设 Milvus 一定按融合分降序返回
            hits = sorted(result["hits"], key=lambda hit: hit["score"], reverse=True)

            if not hits:
                decisions.append(
                    {
                        "intent": intent,
                        "top1": None,
                        "gap": None,
                        "ratio": None,
                        "verdict": "none",
                    }
                )
                continue

            top1 = hits[0]["score"]
            gap = top1 - hits[1]["score"] if len(hits) > 1 else top1
            top1_name = hits[0]["item_name"]
            ratio = self._literal_ratio(intent, top1_name)

            if top1 >= self.CONFIRM_SCORE and gap >= self.CONFIRM_GAP:
                if ratio >= self.LITERAL_RATIO or top1 >= self.HIGH_SCORE:
                    if top1_name not in confirmed:
                        confirmed.append(top1_name)
                    verdict = "confirm"
                else:
                    # 分数够、但字面只重合一小段 → 同品类不同型号，让用户确认
                    for hit in hits[: self.MAX_OPTIONS]:
                        if hit["score"] >= top1 - self.OPTION_GAP:
                            if hit["item_name"] not in options:
                                options.append(hit["item_name"])
                    verdict = "clarify"
            elif top1 >= self.CLARIFY_SCORE:
                for hit in hits[: self.MAX_OPTIONS]:
                    if hit["score"] >= top1 - self.OPTION_GAP:
                        if hit["item_name"] not in options:
                            options.append(hit["item_name"])
                verdict = "clarify"
            else:
                verdict = "none"

            decisions.append(
                {
                    "intent": intent,
                    "top1": top1,
                    "gap": gap,
                    "ratio": ratio,
                    "verdict": verdict,
                }
            )

        for decision in decisions:
            top1 = "-" if decision["top1"] is None else f"{decision['top1']:.4f}"
            gap = "-" if decision["gap"] is None else f"{decision['gap']:.4f}"
            ratio = "-" if decision["ratio"] is None else f"{decision['ratio']:.2f}"
            print(
                f"[{self.name}] 对齐[{decision['intent']}] "
                f"top1={top1} gap={gap} 字面={ratio} → {decision['verdict']}"
            )

        return {
            "confirmed_item_names": confirmed,
            "options": options,
            "decisions": decisions,
        }

    # 老师原版拼作 _step_7_chek_confirmation（笔误），这里用正确拼写，行为一致
    def _step_7_check_confirmation(self, align_result: Dict) -> Tuple[List[str], str]:
        """
        三种结论 → (要写进 state 的 item_names, answer)。

            确认 → item_names=官方名, answer=""
            澄清 → item_names=[],     answer=反问话术
            查无 → item_names=[],     answer=兜底话术

        answer 用 "" 而不是删掉这个键：主图路由统一用 state.get("answer") 判空，
        显式空串比「键存不存在」更稳，也把「本轮没有结论」这件事说清楚了。
        """
        confirmed = align_result["confirmed_item_names"]
        options = align_result["options"]

        if confirmed:
            return confirmed, ""

        if options:
            options_text = "、".join(options)
            return [], (
                f"您是想要咨询如下的产品内容吗：{options_text}？"
                "请明确一下型号，我再帮您查。"
            )

        return [], "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"

    def _step_8_write_history(
        self,
        session_id: str,
        message_id: str,
        original_query: str,
        rewritten_query: str,
        item_names: List[str],
        answer: str,
    ) -> None:
        """
        把本轮结果写回 Mongo，只更新本轮那一条（靠 message_id 做 $set）。

        这里特意不动历史消息：老师版会把本轮确认名回填到历史里所有
        item_names 为空的消息上，第 2 轮就把第 1 轮的结论改掉了，越聊越乱。
        本轮这条在 step3 已经插入，所以这里第二次 save 是「更新」不是「新增」。

        answer 非空（澄清/查无）时再补一条 assistant 消息，前端刷新能看到
        机器人这轮到底说了什么；answer 为空（正常检索）就只更新用户那条。
        """
        if answer:
            save_chat_message(
                session_id=session_id,
                role="assistant",
                text=answer,
                rewritten_query=rewritten_query,
                item_names=item_names,
            )

        save_chat_message(
            session_id=session_id,
            role="user",
            text=original_query,
            rewritten_query=rewritten_query,
            item_names=item_names,
            message_id=message_id,  # 有值 = 更新，不新增
        )
        print(f"[{self.name}] 已回填本轮消息 message_id={message_id}")


if __name__ == "__main__":
    """
    单节点自测：不经过主图，直接跑 process，看 step6/7 的判定准不准。

    为什么单独写这个：主图会连 b/c/d 一起跑，日志里夹着三个空壳节点的输出；
    只看 a 的结论时用这个更快。注意它验证不了「短路」——answer 非空时
    主图跳不跳 b/c/d，要用 query_processor/main_graph.py 跑整链路才算数。
    """
    node = NodeItemNameConfirm()
    cases = [
        ("① 库里有，期望 confirm", "老铁，那啥，华为MateBookB5这个东东，咋鼓捣上啊？"),
        ("② 库里没有，期望 clarify/none", "迅饶网关这个东东，咋鼓捣上啊？"),
        ("③ 没有商品名，期望 none", "老铁，那啥，这东西咋弄啊？"),
    ]

    for label, query in cases:
        print("\n" + "=" * 70)
        print(f"用例 {label}：{query}")
        print("=" * 70)
        result = node.process({"session_id": "debug_001", "original_query": query})
        print(f"[结果] item_names={result.get('item_names')} answer={result.get('answer')!r}")
