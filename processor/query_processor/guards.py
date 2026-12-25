"""旅游知识库问答轻量守卫：在检索前拦截必须澄清/越界/未收录的问题。

规则全部基于关键词，避免为简单判定多调一次 LLM：
1. 退款类问题未指明产品类型 -> 反问具体产品（资料《回答边界与澄清规则》要求）；
2. 真正的动态信息 -> 明确说明不在知识库范围，sources 置空：
   - 天气/气温/下雨等即时天气；
   - 余票/房态/库存等天然实时数据；
   - 时间词（今天/实时/最新等）+ 航班/机票/房价/班次/时刻。
   静态票价、开放时间、优惠等不拦截，交由检索与 Prompt 说明“资料时效、以官方为准”。
3. 指向未收录目的地/景区（如北京环球影城）且未涉及已覆盖目的地 -> 直接说明未收录。
"""

from typing import Optional, Tuple

from config.travel_kb_config import (
    COVERED_DESTINATION_KEYWORDS,
    DYNAMIC_INFO_KEYWORDS,
    NOT_FOUND_TEXT,
    REALTIME_DIRECT_KEYWORDS,
    REALTIME_MARKERS,
    REALTIME_NOT_SUPPORTED_TEXT,
    REALTIME_WEATHER_KEYWORDS,
    REFUND_CLARIFY_TEXT,
    REFUND_INTENT_KEYWORDS,
    REFUND_PRODUCT_KEYWORDS,
    UNCOVERED_ENTITY_KEYWORDS,
)


def _contains_any(text: str, keywords) -> bool:
    return any(k and k in text for k in keywords)


def check_guard(query: str) -> Optional[Tuple[str, str]]:
    """返回 (guard_type, fixed_answer)；无需拦截时返回 None。"""
    text = (query or "").strip()
    if not text:
        return None

    # 1. 退款未说明具体产品 -> 先澄清
    if _contains_any(text, REFUND_INTENT_KEYWORDS) and not _contains_any(text, REFUND_PRODUCT_KEYWORDS):
        return "clarify", REFUND_CLARIFY_TEXT

    # 2. 真正的动态信息 -> 明确不在知识库范围
    if _contains_any(text, REALTIME_WEATHER_KEYWORDS):
        return "realtime", REALTIME_NOT_SUPPORTED_TEXT
    if _contains_any(text, REALTIME_DIRECT_KEYWORDS):
        return "realtime", REALTIME_NOT_SUPPORTED_TEXT
    if _contains_any(text, REALTIME_MARKERS) and _contains_any(text, DYNAMIC_INFO_KEYWORDS):
        return "realtime", REALTIME_NOT_SUPPORTED_TEXT

    # 3. 未收录目的地/景区（问题同时提到已覆盖目的地时不拦截，交给检索）
    if _contains_any(text, UNCOVERED_ENTITY_KEYWORDS) and not _contains_any(text, COVERED_DESTINATION_KEYWORDS):
        return "not_found", NOT_FOUND_TEXT

    return None
