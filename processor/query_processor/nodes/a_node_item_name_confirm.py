"""问答 a 节点：问题改写与历史准备。

说明：资料按主题检索/对齐会让随机提问受到人为主题划分限制，现已改为全局检索。
本节点保留原节点名与类名用于兼容现有问答图和进度标签，但不再：
1. 调用模型提取 item_names；
2. 到 ITEM_NAME_COLLECTION 做主题对齐；
3. 返回主题候选要求用户澄清或用主题范围拒答。

现在只做两件事：
1. 读取最近历史并保存 user 消息；
2. 有历史时用 LLM 把当前问题改写为独立完整的问句（无历史时直接使用原问题，减少一次调用），
   然后始终进入全局向量检索（可选同时联网搜索）。
"""

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from processor.query_processor.base import NodeBase
from processor.query_processor.guards import check_guard
from processor.query_processor.prompt.item_name_confirm import (
    QUERY_REWRITE_SYSTEM_PROMPT,
    QUERY_REWRITE_TEMPLATE,
)
from processor.query_processor.state import QueryGraphState
from utils.llm_utils import get_llm_client
from utils.mongo_history_utils import get_recent_messages, save_chat_message

logger = logging.getLogger(__name__)


def _parse_json_object(content: str) -> dict:
    """解析 LLM 输出中的 JSON 对象，容忍代码块包裹。"""
    text = (content or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1]).strip()
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            result, _ = decoder.raw_decode(text[index:])
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            continue
    raise ValueError(f"LLM 返回的不是合法 JSON 对象：{content!r}")


class NodeItemNameConfirm(NodeBase):
    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        print(f"{self.name} is running ...")

        session_id = str(state.get("session_id") or "")
        original_query = str(state.get("original_query") or "").strip()
        if not session_id:
            raise ValueError("session_id is None")
        if not original_query:
            raise ValueError("original_query is None")

        history = get_recent_messages(session_id, limit=10)
        state["history"] = history

        message_id = save_chat_message(
            session_id=session_id,
            role="user",
            text=original_query,
            user_id=str(state.get("user_id") or ""),
            username=str(state.get("username") or ""),
        )
        state["message_id"] = message_id

        rewritten_query = original_query
        if history:
            rewritten_query = self._step_rewrite_query(history, original_query) or original_query

        state["sources"] = []
        state["rewritten_query"] = rewritten_query
        # 全局检索：不再做主题对齐/过滤，也不再因主题不明确要求澄清
        state["item_names"] = []
        state["knowledge_items"] = []
        state["local_search_enabled"] = True
        state["answer"] = ""

        # 轻量守卫：澄清 / 实时信息 / 未收录实体直接短路，不进入检索
        guard = check_guard(rewritten_query)
        if guard:
            guard_type, answer = guard
            state["answer"] = answer
            print(f"[{self.name}] 守卫命中：{guard_type} query={rewritten_query}")
        else:
            print(
                f"[{self.name}] 全局检索模式 rewritten={rewritten_query} "
                f"webs={bool(state.get('enable_web_search'))}"
            )

        # 回写本轮 user 消息的快照（item_names 为空）；assistant 由 g 节点保存
        self._save_history(session_id, message_id, original_query, state)
        return state

    # ---------- 结合历史改写问题（不提取主题） ----------
    def _step_rewrite_query(self, history, original_query):
        history_text = ""
        for m in history or []:
            role = "用户" if m.get("role") == "user" else "助手"
            text = (m.get("text") or "").strip()
            if text:
                history_text += f"{role}:{text}\n"
        if not history_text:
            return original_query

        try:
            client = get_llm_client(json_mode=True)
            messages = [
                SystemMessage(content=QUERY_REWRITE_SYSTEM_PROMPT),
                HumanMessage(content=QUERY_REWRITE_TEMPLATE.format(
                    history_text=history_text, query=original_query
                )),
            ]
            content = client.invoke(messages).content
            print(f"[{self.name}] LLM 改写返回：{content}")
            result = _parse_json_object(content)
            rewritten = str(result.get("rewritten_query") or "").strip()
            return rewritten or original_query
        except Exception as e:
            # 改写只是辅助多轮指代消解，失败时退回原问题，不影响后续检索
            logger.warning("LLM 改写问题失败，使用原问题继续检索：%s", e)
            return original_query

    def _save_history(self, session_id, message_id, original_query, state):
        save_chat_message(
            session_id,
            "user",
            original_query,
            rewritten_query=state.get("rewritten_query") or "",
            item_names=[],
            message_id=message_id,
            user_id=str(state.get("user_id") or ""),
            username=str(state.get("username") or ""),
        )


if __name__ == "__main__":
    node = NodeItemNameConfirm()
    res = node.process({
        "session_id": "debug_travel_001",
        "original_query": "三亚有哪些必去景点？",
    })
    print(res.get("rewritten_query"), res.get("answer"))
