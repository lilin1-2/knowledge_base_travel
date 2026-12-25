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
        "专列", "列车",
    ],
    "景点": [
        "景点", "景区", "必去景点", "景点推荐", "景点清单", "门票",
        "游玩", "打卡", "景点门票", "票务", "购票",
    ],
    "线路": [
        "线路", "路线", "行程", "行程推荐", "旅游线路", "行程规划",
        "跟团游", "跟团", "几日游", "自由行",
    ],
    "美食": [
        "美食", "小吃", "餐饮", "吃什么", "特色美食", "美食推荐",
        "餐厅", "名菜", "名点", "特色菜",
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
# 相对阈值：低于首条重排分数的该比例时，视为低相关尾部噪声直接丢弃
RERANK_RELATIVE_CUTOFF = 0.65
MAX_CONTEXT_CHARS = 12000

# 轻量守卫规则（澄清 / 实时信息 / 未收录实体）
REFUND_INTENT_KEYWORDS = ("退款", "退票", "退费", "退改", "取消", "改期", "改签")
REFUND_PRODUCT_KEYWORDS = (
    "机票", "航班", "飞机", "火车", "高铁", "动车", "车票",
    "酒店", "宾馆", "民宿", "住宿", "门票", "景区", "景点",
    "跟团", "自由行", "套餐", "行程", "线路", "租车", "包车", "游艇", "餐厅", "餐饮",
)
# 仅拦截真正的动态信息：天气/气温/下雨（即时天气）、余票/房态/库存（天然实时数据）、
# 以及“今天/实时/最新”等时间词 + 航班/机票/房价/班次/时刻。
# 静态票价、开放时间、优惠等不拦截，交由检索与 Prompt 说明“资料时效、以官方为准”。
REALTIME_WEATHER_KEYWORDS = ("天气", "气温", "温度", "下雨", "降雨", "下雪")
REALTIME_DIRECT_KEYWORDS = ("余票", "房态", "库存")
REALTIME_MARKERS = ("今天", "明天", "后天", "现在", "此刻", "实时", "目前", "当前", "这会儿", "最新", "当天")
DYNAMIC_INFO_KEYWORDS = ("航班", "机票", "房价", "班次", "时刻", "车次")
# 知识库未收录的常见目的地/景点（命中且问题不含已覆盖目的地时才短路）
UNCOVERED_ENTITY_KEYWORDS = (
    "北京环球影城", "环球影城", "上海迪士尼", "迪士尼", "北京", "上海", "广州",
    "西安", "云南", "丽江", "大理", "桂林", "张家界", "黄山", "厦门", "重庆",
    "南京", "香港", "澳门",
)
COVERED_DESTINATION_KEYWORDS = (
    "三亚", "成都", "杭州", "山东", "济南", "青岛", "泰安", "曲阜", "威海", "烟台",
    "海南", "海口", "陵水", "保亭", "五指山", "亚龙湾", "海棠湾", "三亚湾", "大东海",
    "蜈支洲岛", "南山", "天涯海角", "呀诺达", "槟榔谷", "分界洲岛", "西溪", "西湖",
    "灵隐寺", "千岛湖", "大熊猫", "宽窄巷子", "锦里", "都江堰", "青城山", "泰山",
    "趵突泉", "大明湖", "栈桥", "崂山", "孔庙", "三孔",
)

# 固定提示文案
CLARIFY_TEXT = (
    "请问您想咨询哪一类旅游资料？可以选：旅游需求、交通、景点、线路、美食、酒店，"
    "或补充更具体的目的地/产品类型。"
)
REFUND_CLARIFY_TEXT = (
    "请问您想咨询哪类产品的退款？如机票、火车票、酒店、门票或跟团游，"
    "补充具体产品后我再为您说明对应的退改规则。"
)
OUT_OF_SCOPE_TEXT = (
    "当前知识库仅覆盖旅游领域资料（旅游需求、交通、景点、线路、美食、酒店），无法回答该问题。"
)
REALTIME_NOT_SUPPORTED_TEXT = (
    "实时天气、实时航班/机票价格、余票、房态、库存等动态信息不在知识库范围内，无法提供当前数据，"
    "请以官方渠道或购票平台最新信息为准。"
)
NOT_FOUND_TEXT = "知识库暂未收录该问题，可换一种问法或补充相关资料。"
AMBIGUOUS_CLARIFY_MARKER = "请问您想咨询哪一条旅游资料？"
AMBIGUOUS_CLARIFY_TEMPLATE = (
    AMBIGUOUS_CLARIFY_MARKER
    + "可选项：{options}。请补充更具体的资料名称或目的地。"
)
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
