from typing import TypedDict, List

class QueryGraphState(TypedDict):
    """
    查询流程图状态
    包含整个查询流程中传递的所有数据。
    """

    session_id: str  # 会话ID
    message_id: str  # 消息ID

    original_query: str  # 用户原始问题

    # 检索过程中的中间数据
    embedding_chunks: list  # 普通向量检索回来的切片
    hyde_embedding_chunks: list  # 已向量化的假设性问题切片
    hyde_doc: str  # HyDE 大模型生成的假设性文档（调试/回溯用）
    web_search_docs: list  # 网络搜索回来的文档

    # 排序过程中的数据
    rrf_chunks: list  # RRF 融合排序后的切片
    reranked_docs: list  # 重排序后的最终 Top-K 文档

    # 生成过程中的数据
    prompt: str  # 组装好的 Prompt
    answer: str  # 最终生成的答案 (三种情况，拒绝，澄清，回答)

    # 辅助信息
    item_names: List[str]  # 对齐确认后的资料主题（内部沿用旧字段名）
    rewritten_query: str  # 改写后的问题
    history: list  # 历史对话记录
    is_stream: bool  # 是否流式输出
    enable_web_search: bool  # 是否开启联网搜索（yes/no 开关，默认 False）
    local_search_enabled: bool  # a 节点是否确认了本地资料主题，False 时跳过本地检索

    # 来源与错误
    sources: list  # 回答引用的本地来源（最多 3 条）
    knowledge_items: List[str]  # 本轮命中的资料主题（兼容前端/日志字段名）
    error: str  # 可读错误信息

    # 用户归属（用于历史消息按用户隔离）
    user_id: str
    username: str
