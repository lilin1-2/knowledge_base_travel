import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from config.travel_kb_config import (
    CLARIFY_TEXT,
    KNOWLEDGE_ITEMS,
    OUT_OF_SCOPE_TEXT,
    detect_knowledge_items_from_text,
    normalize_knowledge_items,
)
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.item_name_confirm import (
    ITEM_NAME_EXTRACT_SYSTEM_PROMPT,
    ITEM_NAME_EXTRACT_TEMPLATE,
)
from processor.query_processor.state import QueryGraphState
from utils.llm_utils import get_llm_client
from utils.mongo_history_utils import get_recent_messages, save_chat_message

logger = logging.getLogger(__name__)

_TRAVEL_OR_REFUND_HINTS = (
    "旅游", "旅行", "游玩", "行程", "攻略", "景点", "景区", "门票", "酒店",
    "住宿", "美食", "小吃", "交通", "机票", "航班", "高铁", "火车", "租车",
    "退款", "退订", "退改", "跟团", "自由行", "几日游", "亲子",
)
_OUT_OF_SCOPE_HINTS = (
    "基金", "股票", "证券", "理财", "保险", "贷款", "汇率", "编程", "python",
    "java", "代码", "医疗", "用药", "天气", "新闻", "政治",
)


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

        # 1 调 LLM 判定范围 + 识别知识项 + 改写；失败/非法 JSON 时走关键词兜底
        scope, knowledge_items, rewritten_query = self._classify_with_fallback(
            history, original_query
        )

        # 2 写回 state，并确定是否短路回答
        state["sources"] = []
        if scope == "travel" and knowledge_items:
            state["item_names"] = knowledge_items
            state["knowledge_items"] = knowledge_items
            state["rewritten_query"] = rewritten_query or original_query
            state["answer"] = ""
        elif scope == "out_of_scope":
            state["item_names"] = []
            state["knowledge_items"] = []
            state["rewritten_query"] = original_query
            state["answer"] = OUT_OF_SCOPE_TEXT
        else:
            state["item_names"] = []
            state["knowledge_items"] = []
            state["rewritten_query"] = original_query
            state["answer"] = CLARIFY_TEXT

        print(
            f"[{self.name}] scope={scope} 知识项={state['knowledge_items']} "
            f"改写={state['rewritten_query']}"
        )

        # 3 回写历史：澄清/越界时由 a 保存 assistant（sources=[]）；travel 时由 g 保存 assistant
        self._step_8_write_history(session_id, message_id, original_query, state)
        return state

    def _step_4_extract_info(self, history, original_query):
        history_text = ""
        for m in history or []:
            role = "用户" if m.get("role") == "user" else "助手"
            text = (m.get("text") or "").strip()
            if text:
                history_text += f"{role}:{text}\n"
        if not history_text:
            history_text = "（无历史对话）"

        client = get_llm_client(json_mode=True)
        messages = [
            SystemMessage(content=ITEM_NAME_EXTRACT_SYSTEM_PROMPT),
            HumanMessage(content=ITEM_NAME_EXTRACT_TEMPLATE.format(
                history_text=history_text, query=original_query
            )),
        ]
        content = client.invoke(messages).content
        print(f"[{self.name}] LLM 返回：{content}")
        result = _parse_json_object(content)

        scope = str(result.get("scope") or "").strip()
        if scope not in {"travel", "clarify", "out_of_scope"}:
            raise ValueError(f"LLM 返回未知 scope：{scope!r}")

        knowledge_items = normalize_knowledge_items(result.get("knowledge_items"))
        rewritten_query = str(result.get("rewritten_query") or "").strip()
        return scope, knowledge_items, rewritten_query

    def _classify_with_fallback(self, history, original_query):
        try:
            scope, knowledge_items, rewritten_query = self._step_4_extract_info(
                history, original_query
            )
        except Exception as e:
            logger.warning("LLM 意图识别失败，改用关键词兜底：%s", e)
            return self._keyword_fallback(history, original_query)

        if scope == "travel" and not knowledge_items:
            # 属于旅游但没识别出知识项：不能检索，转澄清
            return "clarify", [], original_query
        if scope in {"clarify", "out_of_scope"}:
            return scope, [], original_query
        return "travel", knowledge_items, rewritten_query or original_query

    def _keyword_fallback(self, history, original_query):
        """LLM 不可用时的确定性兜底，保证澄清/越界/范围说明仍可工作。"""
        items = detect_knowledge_items_from_text(original_query)
        rewritten_query = original_query

        # 澄清后用户只回答类别（如“酒店/门票/跟团游/机票”）时，结合上一轮问题改写
        prev_user_query = self._previous_query_before_clarify(history)
        if items and prev_user_query:
            rewritten_query = f"{prev_user_query}（{original_query}）"

        if items:
            return "travel", items, rewritten_query

        lowered = original_query.lower()
        if any(hint in lowered for hint in _OUT_OF_SCOPE_HINTS):
            return "out_of_scope", [], original_query
        if any(hint in original_query for hint in _TRAVEL_OR_REFUND_HINTS):
            return "clarify", [], original_query
        return "out_of_scope", [], original_query

    @staticmethod
    def _previous_query_before_clarify(history):
        """若历史末尾是 a 节点的澄清回答，返回该澄清前的用户问题。"""
        if not history:
            return ""
        last_assistant = None
        for m in reversed(history):
            if m.get("role") == "assistant":
                last_assistant = m
                break
        if not last_assistant:
            return ""
        text = (last_assistant.get("text") or "").strip()
        if text != CLARIFY_TEXT and "哪一类旅游资料" not in text:
            return ""
        for m in reversed(history):
            if m.get("role") == "user":
                return (m.get("text") or "").strip()
        return ""

    def _step_8_write_history(self, session_id, message_id, original_query, state):
        # 先回写本轮 user（保证时间戳早于本轮 assistant），再保存澄清/越界回答
        save_chat_message(
            session_id,
            "user",
            original_query,
            rewritten_query=state.get("rewritten_query") or "",
            item_names=state.get("knowledge_items") or [],
            message_id=message_id,
            user_id=str(state.get("user_id") or ""),
            username=str(state.get("username") or ""),
        )
        if state.get("answer"):
            save_chat_message(
                session_id,
                "assistant",
                state["answer"],
                rewritten_query=state.get("rewritten_query") or "",
                item_names=[],
                sources=[],
                user_id=str(state.get("user_id") or ""),
                username=str(state.get("username") or ""),
            )


if __name__ == "__main__":
    node = NodeItemNameConfirm()
    res = node.process({
        "session_id": "debug_travel_001",
        "original_query": "三亚有哪些必去景点？",
    })
    print(res.get("knowledge_items"), res.get("answer"), res.get("rewritten_query"))
