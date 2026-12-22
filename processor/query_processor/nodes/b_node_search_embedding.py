import json

from config.milvus_config import milvus_config
from config.travel_kb_config import KB_ERROR_TEXT
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import get_milvus_client, hybrid_search, create_hybrid_search_requests

#将 A 节点处理好的问题转换成向量，然后去 Milvus 知识库中搜索相关的文本片段
class NodeSearchEmbedding(NodeBase):
    name: str = "node_search_embedding"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        读：rewritten_query（a 节点改写后的书面问句）、item_names（a 节点确认的知识项）
        干：BGE-M3 稠密+稀疏两路向量 → kb_chunks_travel 混合检索（按 item_name 过滤）
        写：embedding_chunks（扁平化的命中列表，给 e 节点做 RRF）
        generate_embeddings：生成稠密向量和稀疏向量，把问题转换成数字
        create_hybrid_search_requests：创建混合检索请求，准备好搜索任务
        hybrid_search：执行混合检索，真正去数据库搜索
        """
        print("原始问题向量检索 is running ...")

        # 条件
        #从整个检索图的状态数据 state 中获取知识项名称
        item_names = state.get("item_names") or []      # 标量过滤条件
        #获取 A 节点改写后的问题
        query = state.get("rewritten_query") or ""      # 搜索问题

        # 没有查询词就没什么可检索的，直接返回空（不抛异常，交给下游兜底）
        #query.strip()：去除字符串首尾的空白字符
        if not query.strip():#如果用户的问题为空，或者只包含空格，就跳过向量检索
            print("rewritten_query 为空，跳过向量检索")
            return {"embedding_chunks": []}

        # 向量化
        embeddings = generate_embeddings([query])
        dense_vector = embeddings["dense"][0]
        sparse_vector = embeddings["sparse"][0]

        # 标量过滤：多个知识项之间是"或"关系；没有名字时不过滤（expr=None）
        # 用 json.dumps 生成 ["a", "b"]，别直接 f"{item_names}"（会拼成 ['a', 'b']）
        expr = (
            f"item_name in {json.dumps(item_names, ensure_ascii=False)}"
            if item_names
            else None
        )

        # 向量搜索
        client = get_milvus_client()
        reqs = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            expr=expr,   # 标量条件过滤
            limit=10,
        )

        response = hybrid_search(
            client=client,
            collection_name=milvus_config.chunks_collection,
            reqs=reqs,
            ranker_weights=(0.8, 0.2),
            # 稀疏向量是内积（分数可能几十），稠密是余弦（0~1）。
            # 不归一化的话 0.8/0.2 的权重等于没设，稠密那一路会被稀疏分压死
            norm_score=True,
            limit=10,
            output_fields=["chunk_id", "content", "item_name", "title", "file_title"],
        )
        if response is None:
            raise RuntimeError(KB_ERROR_TEXT)

        # hybrid_search 返回 list[list[hit]]，hit 形如 {"id", "distance", "entity"}
        # 这里"拍平"成扁平 dict，e 节点 RRF 直接用
        chunks = []
        for hit in (response[0] if response else []):
            entity = hit.get("entity", {})
            chunks.append({
                "chunk_id": entity.get("chunk_id"),
                "content": entity.get("content"),
                "item_name": entity.get("item_name"),
                "title": entity.get("title"),
                "file_title": entity.get("file_title"),
                "score": hit.get("distance"),
            })

        print(f"向量检索命中 {len(chunks)} 条")
        return {"embedding_chunks": chunks}


if __name__ == "__main__":
    init_state = {
        "item_names": ["景点"],
        "rewritten_query": "三亚有哪些必去景点？",
    }
    response = NodeSearchEmbedding().process(state=init_state)
    print(json.dumps(response, ensure_ascii=False, indent=4))
