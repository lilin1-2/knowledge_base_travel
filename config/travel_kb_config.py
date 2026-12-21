"""旅游知识库（1.1）集中配置与常量。"""

import re
from typing import Iterable, List

# 固定 6 个知识项，顺序即前端/筛选/展示的固定顺序
KNOWLEDGE_ITEMS: List[str] = ["旅游需求", "交通", "景点", "线路", "美食", "酒店"]
KNOWLEDGE_ITEM_SET = set(KNOWLEDGE_ITEMS)

# 别名 -> 规范名：用于 LLM 返回归一化与关键词兜底
KNOWLEDGE_ITEM_ALIASES = {
    "旅游需求": [
        "旅游需求", "旅游资料", "资料范围", "资料类型", "知识库范围",
        "资料清单", "知识库资料", "需求说明",
    ],
    "交通": [
        "交通", "交通指南", "交通方式", "交通攻略", "机票", "航班",
        "火车", "高铁", "动车", "租车", "接送机", "怎么去", "怎么到",
    ],
    "景点": [
        "景点", "景区", "必去景点", "景点推荐", "景点清单", "门票",
        "游玩", "打卡", "景点门票",
    ],
    "线路": [
        "线路", "路线", "行程", "行程推荐", "旅游线路", "行程规划",
        "跟团游", "跟团", "几日游", "自由行",
    ],
    "美食": [
        "美食", "小吃", "餐饮", "吃什么", "特色美食", "美食推荐",
        "餐厅",
    ],
    "酒店": [
        "酒店", "住宿", "住哪", "住哪里", "住哪个", "宾馆", "民宿",
        "住宿区域", "住宿指南", "酒店推荐",
    ],
}

# 检索与上下文参数
TOP_K_SOURCES = 3
MAX_CONTEXT_DOCS = 3
RERANK_MIN_SCORE = 0.2
MAX_CONTEXT_CHARS = 12000

# 固定提示文案
CLARIFY_TEXT = (
    "请问您想咨询哪一类旅游资料？可以选：旅游需求、交通、景点、线路、美食、酒店，"
    "或补充更具体的目的地/产品类型。"
)
OUT_OF_SCOPE_TEXT = (
    "当前知识库仅覆盖旅游领域资料（旅游需求、交通、景点、线路、美食、酒店），无法回答该问题。"
)
NOT_FOUND_TEXT = "知识库暂未收录该问题，可换一种问法或补充相关资料。"
LLM_ERROR_TEXT = "模型服务暂时不可用，请稍后重试"
KB_ERROR_TEXT = "知识库暂时不可用，请稍后重试"


class LLMServiceError(RuntimeError):
    """回答模型调用失败（网络/超时/鉴权等）。"""

# 文件名前缀（“知识项-文档名”）识别
_ITEM_PREFIX_RE = re.compile(r"^(旅游需求|交通|景点|线路|美食|酒店)(?:[-_—－:：\s]|$)")


def normalize_knowledge_items(items: Iterable) -> List[str]:
    """把任意输入归一化成 6 个规范知识项，去重并保持固定顺序。"""
    if items is None:
        return []
    if isinstance(items, str):
        raw_items = [items]
    else:
        try:
            raw_items = list(items)
        except TypeError:
            raw_items = [items]

    found = set()
    for raw in raw_items:
        if not isinstance(raw, str):
            continue
        text = raw.strip()
        if not text:
            continue
        for canonical in KNOWLEDGE_ITEMS:
            if canonical in text or text in KNOWLEDGE_ITEM_ALIASES[canonical]:
                found.add(canonical)
                continue
            for alias in KNOWLEDGE_ITEM_ALIASES[canonical]:
                if alias and alias in text:
                    found.add(canonical)
                    break
    return [item for item in KNOWLEDGE_ITEMS if item in found]


def detect_knowledge_items_from_text(text: str) -> List[str]:
    """关键词兜底：从用户问题/文件名中识别知识项。"""
    return normalize_knowledge_items(text or "")


def detect_prefix_knowledge_item(file_title: str) -> str:
    """识别“知识项-文档名”前缀，未命中返回空字符串。"""
    if not file_title:
        return ""
    match = _ITEM_PREFIX_RE.match(file_title.strip())
    return match.group(1) if match else ""
