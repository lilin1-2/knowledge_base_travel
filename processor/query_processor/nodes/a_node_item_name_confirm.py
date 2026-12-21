import json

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
    name: str = "node_item_name_confirm"

    # 阈值按本机 kb_item_names 实测分数校准，别照搬 0.8
    CONFIRM_SCORE = 0.65   # 到这一档且领先足够 → 确认
    CONFIRM_GAP = 0.10     # 领先第二名不到这个数 → 别自信，转澄清
    CLARIFY_SCORE = 0.55   # 到这一档 → 值得反问一句
    LITERAL_RATIO = 0.6    # 抽取名与官方名的字面重合度下限
    HIGH_SCORE = 0.85      # 分数极高时可放宽字面要求
    OPTION_GAP = 0.05      # 反问候选与第一名的分差范围
    MAX_OPTIONS = 2        # 反问最多列几个

    def process(self, state: QueryGraphState) -> QueryGraphState:
        print(f"{self.name} is running ...")

        # 1 校验入参
        # session_id 统一转 str：主图示例传的是 123(int)，不转去 Mongo 查历史会查不到但不报错
        session_id = str(state.get("session_id") or "")
        original_query = str(state.get("original_query") or "")
        if not session_id:
            raise ValueError("session_id is None")
        if not original_query:
            raise ValueError("original_query is None")

        # 2 查询历史（给 LLM 做指代消解，g 节点也会用）
        # 获取上下文，为step4的LLM提供理解当前问题所需亚奥的信息
        # 根据session-id，从MongoDB中获取最近的历史消息
        history = get_recent_messages(session_id)
        # 将获取到的历史消息返回给process（）,Step 4 调用 LLM 时，就会使用这些历史消息
        state["history"] = history

        # 3 先把用户这句话存进 Mongo，拿到 message_id（step8 用它更新同一条）
        message_id = save_chat_message(
            session_id=session_id,  # 当前会话id
            role="user",            # 消息发送者user
            text=original_query,    # 用户发送的原始问题
        )
        # 拿这个id，后面的step8还需要更新这条消息
        # 为了后续 Step 8 能通过这个 ID 找到原来的消息，并更新处理结果

        # 4 调 LLM 抽商品名 + 改写问题
        result = self._step_4_extract_info(history, original_query)
        # 归一化：入库侧名字都删掉了空格（BrotherHAK180 / HUAWEIMateBookB5-330），
        # 查询侧必须同样处理，否则稀疏向量的关键词对不上
        item_names = [n.replace(" ", "") for n in result["item_names"]]
        rewritten_query = result["rewritten_query"]
        state["message_id"] = message_id
        state["rewritten_query"] = rewritten_query
        print(f"[{self.name}] 商品名={item_names} 改写={rewritten_query}")

        # 5/6 向量化查库 + 结果对齐
        align_result = {}
        if item_names:
            align_result = self._step_6_align_item_names(
                self._step_5_vectorize_and_query(item_names)
            )

        # 7 三种结论写回 state
        self._step_7_check_confirmation(state, align_result)

        # 8 回写 Mongo（只改本轮这一条）
        self._step_8_write_history(
            session_id, message_id, original_query,
            state["rewritten_query"], state["item_names"], state["answer"],
        )
        return state

    def _step_4_extract_info(self, history, original_query):
        # 历史拼成 "role:content\n" 文本，模型靠 user:/assistant: 前缀区分谁说的
        # 创建一个空字符串，把多条历史消息拼接成一段完整的文本
        history_text = ""
        for m in history:
            # +=：表示在原来的字符串后面继续追加内容
            history_text += f"{m['role']}:{m['text']}\n"

        # 创建LLM客户端，使用JSON，让返回的数据更加规范，方便python处理
        client = get_llm_client(json_mode=True)
        messages = [
            # 系统消息：告诉LLM你是谁、你需要完成什么任务、应该遵守什么规则
            SystemMessage(content=ITEM_NAME_EXTRACT_SYSTEM_PROMPT),
            # SystemMessage 负责规定任务和规则，HumanMessage 负责提供历史对话和当前问题
            # 用户消息：用于传递本次任务的具体内容，也就是让 LLM 根据历史上下文和当前问题，完成商品名称提取
            HumanMessage(content=ITEM_NAME_EXTRACT_TEMPLATE.format(
                # .format（）把变量里的实际内容填入模板中的对应位置也就是ITEM_NAME_EXTRACT_TEMPLATE中
                history_text=history_text, query=original_query)),
        ]
        # 把准备好的消息发送给大模型，让它处理，然后拿回模型的回答
        content = client.invoke(messages).content
        print(f"[{self.name}] LLM 返回：{content}")

        try:
            # json.loads(),将JSON字符串转换成python数据类型（字典）
            result = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"LLM 返回的不是合法 JSON：{content!r}") from e
        # 双保险：字段缺失就补默认值
        if not isinstance(result.get("item_names"), list):
            result["item_names"] = []
        if not result.get("rewritten_query"):
            result["rewritten_query"] = original_query
        #item_names = result.get("item_names", [])
        #rewritten_query = result.get("rewritten_query", "")
        return result

    # 把用户提取出来的商品名称转换成向量，然后去 Milvus 中搜索，找到最接近的官方商品名称
    def _step_5_vectorize_and_query(self, item_names):
        # generate_embeddings（）把商品名称转换成计算机可以用于检索的向量数据
        # 把商品名称转换成稠密和稀疏向量
        embeddings = generate_embeddings(item_names)
        # 获取milvus客户端
        client = get_milvus_client()
        # 获取 Milvus 中商品名称对应的集合名称
        collection_name = milvus_config.item_name_collection
        results = []
        # index:商品名称前面的序号，ident：商品名称，enumerate：默认从0开始计数
        for index, intent in enumerate(item_names):
            # 创建混合检索请求,
            reqs = create_hybrid_search_requests(
                # 从embeddings字典中，取出当前商品名称对应的稠密向量
                embeddings["dense"][index],
                # 从字典中取出当前商品名称对应的稀疏向量
                embeddings["sparse"][index],
                limit=5,  # 稠密检索和稀疏检索各自最多每一路各取 5条候选结果
            )
            search_res = hybrid_search(
                client=client,
                collection_name=collection_name,
                reqs=reqs,
                # 决定两路检索分数融合时的权重
                ranker_weights=(0.8, 0.2),  # 稠密 0.8 / 稀疏 0.2
                # 先把不同检索方式产生的分数进行归一化，让他们处于更适合比较的范围，在进行加权融合
                norm_score=True,
                limit=5,  # 两路结果融合后，最终最多保留 5条
                # 只返回商品名称，不需要其他字段
                output_fields=["item_name"],
            )
            hits = []
            # hybrid_search 失败时返回 None，不判会 None[0] 直接 TypeError
            if search_res:
                for hit in search_res[0]:
                    # hit["entity"]:先拿到内部的商品信息字典
                    # ["item_name"]:再从里面拿到商品名称
                    hits.append({
                        "item_name": hit["entity"]["item_name"],
                        "score": hit["distance"],
                    })
            # 把意图及其检索结果放在一起
            results.append({"intent": intent, "hits": hits})
        # 商品名-生成向量-Milvus混合检索-整理商品名称和分数-返回结果
        # 最终返回包含几个字典的列表，每个字典对应一个意图及其检索结果
        return results

    @staticmethod
    # 计算用户提取出来的商品名称，与知识库官方商品名称之间的字面相似程度
    def _literal_ratio(extracted, official):
        """最长公共子串长度 / 抽取名长度，衡量字面像不像。"""
        # .replace(),删除字符串中的普通空格。.lower():把英文字母统一转换成小写
        a = (extracted or "").replace(" ", "").lower()
        b = (official or "").replace(" ", "").lower()
        if not a:
            return 0.0
        #初始化动态规划数组，多出一个0位置，是因为动态规划需要在数组最前面预留一个位置，作为初始状态
        prev = [0] * (len(b) + 1)#记录上一轮字符串比较的结果
        best = 0                  #记录目前找到的最长公共子串长度
        for ca in a:
            #当前这一轮的计算结果
            cur = [0] * (len(b) + 1)
            for j, cb in enumerate(b, start=1):
                #如果当前的两个字符串相同，就在上一轮对应位置的公共子串长度上加1
                if ca == cb:
                    cur[j] = prev[j - 1] + 1
                    best = max(best, cur[j])
            #把当前这一轮的计算结果保存起来，供下一轮使用
            prev = cur
            #best：两个商品名称的最长公共子串长度，len(a)：用户提取出来的商品名称长度
            #字面覆盖度 = 最长公共子串长度 ÷ 用户提取名称长度
        return best / len(a)

    def _step_6_align_item_names(self, search_results):
        confirmed, options = [], []
        for res in search_results:
            intent = res["intent"]
            # 防御式排序：不假设 Milvus 一定按融合分降序返回
            #sorted(),对列表进行排序
            #key=lambda h: h["score"]：告诉python按照每个字典中的score排序
            #reverse=True：降序排列，也就是从大到小
            #reverse=False：从小到大排列（升序），也是默认值
            hits = sorted(res["hits"], key=lambda h: h["score"], reverse=True)
            #hits：代表向量检索返回的候选商品列表
            if not hits:
                continue
            top = hits[0]
            #score：第一名的向量相似度
            score = top["score"]

            #gap：第一名和第二名之间的分数差距
            #- 如果候选商品数量大于 1，就计算第一名和第二名的分差。
            #- 如果候选商品数量只有 1 个，就直接把第一名的分数赋给 gap
            gap = score - hits[1]["score"] if len(hits) > 1 else score
            #radio：计算用户提取出来的商品名称，与知识库官方商品名称之间的字面重合程度
            ratio = self._literal_ratio(intent, top["item_name"])
            print(f"[{self.name}] 对齐[{intent}] top1={score:.4f} "
                  f"gap={gap:.4f} 字面={ratio:.2f}")

            #1. 向量相似度至少达到 0.65。
            #2. 第一名与第二名的分差至少达到 0.10。
            #3. 字面重合程度至少达到 0.6，或者向量相似度达到 0.85。
            if (score >= self.CONFIRM_SCORE
                    and gap >= self.CONFIRM_GAP
            #特殊情况：如果向量相似度特别高，达到 0.85，即使字面重合程度不足，也允许通过这一关
                    and (ratio >= self.LITERAL_RATIO or score >= self.HIGH_SCORE)):
                if top["item_name"] not in confirmed:
                    confirmed.append(top["item_name"])

            #确认不了，就尝试澄清
            elif score >= self.CLARIFY_SCORE:
                # 分数够、但字面只重合一小段 → 同品类不同型号，让用户确认
                for hit in hits[: self.MAX_OPTIONS]:
                    if hit["score"] >= score - self.OPTION_GAP:
                        if hit["item_name"] not in options:
                            options.append(hit["item_name"])
        #confirmed_item_names：已经确认的商品名  options：需要用户进一步确认的候选商品
        return {"confirmed_item_names": confirmed, "options": options}

    # 老师原版拼作 _step_7_chek_confirmation（笔误），这里用正确拼写，行为一致
    def _step_7_check_confirmation(self, state, align_result):
        #.get（）：如果字典中不存在这个键，它不会直接报 KeyError，而是返回 None
        confirmed = align_result.get("confirmed_item_names") or []
        options = align_result.get("options") or []

        if confirmed:
            state["item_names"] = confirmed
            #商品名称已经确认，可以继续进行后续的知识库检索，不要提前结束流程
            state["answer"] = ""
        #进入澄清分支
        elif options:
            state["item_names"] = []
            state["answer"] = (
                "您是想要咨询如下的产品内容吗:"
                + "、".join(options) #使用指定的分隔符，把列表中的多个字符串拼接起来,会把分隔符放在每两个相邻元素之间，不会放在开头或结尾
                + "?请明确一下型号?"
            )
        #没有找到相关产品,拒绝
        else:
            state["item_names"] = []
            state["answer"] = "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"

    def _step_8_write_history(self, session_id, message_id, original_query,
                              rewritten_query, item_names, answer):
        #如果 answer 不为空，就执行下面的代码，相当于if False
        if answer:
            save_chat_message(
                session_id, "assistant", answer,
                rewritten_query=rewritten_query,
                item_names=item_names,
            )
        #无论商品是否确认成功，用户都已经提出了问题，所以这条原始提问都应该保存到聊天历史中
        save_chat_message(
            session_id, "user", original_query,
            rewritten_query=rewritten_query,
            item_names=item_names,
            message_id=message_id,   # 有值=更新，不新增
        )


if __name__ == "__main__":
    node = NodeItemNameConfirm()
    cases = [
        "老铁，那啥，华为MateBookB5这个东东，咋鼓捣上啊？",
        "迅饶网关这个东东，咋鼓捣上啊？",
    ]
    for query in cases:
        res = node.process({"session_id": "debug_001", "original_query": query})
        print(res["item_names"], res["answer"])
