import json

from config.milvus_config import milvus_config
from config.travel_kb_config import KB_ERROR_TEXT
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import get_milvus_client, hybrid_search, create_hybrid_search_requests


class NodeSearchEmbedding(NodeBase):
    name: str = "node_search_embedding"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """全局向量检索：不再按资料主题 item_name 过滤。

        读：rewritten_query（a 节点改写后的问句，缺失时退回 original_query）
        做：BGE-M3 稠密+稀疏两路向量 → 全量 kb_chunks 混合检索（expr=None）
        写：embedding_chunks（扁平化的命中列表，给 e 节点做 RRF）
        """
        print("原始问题向量检索 is running ...")

        query = (
            state.get("rewritten_query")
            or state.get("original_query")
            or ""
        )
        if not query.strip():
            print("查询词为空，跳过向量检索")
            return {"embedding_chunks": []}

        embeddings = generate_embeddings([query])
        dense_vector = embeddings["dense"][0]
        sparse_vector = embeddings["sparse"][0]

        # 不做主题过滤：在整个正文切片集合中全局召回
        client = get_milvus_client()
        reqs = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            limit=10,
        )

        response = hybrid_search(
            client=client,
            collection_name=milvus_config.chunks_collection,
            reqs=reqs,
            ranker_weights=(0.8, 0.2),
            # 稀疏分数量纲与稠密不同，归一化后再融合权重才有效
            norm_score=True,
            limit=10,
            output_fields=["chunk_id", "content", "item_name", "title", "file_title"],
        )
        if response is None:
            raise RuntimeError(KB_ERROR_TEXT)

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
        "rewritten_query": "山东有哪些必去的景点？",
    }
    response = NodeSearchEmbedding().process(state=init_state)
    print(json.dumps(response, ensure_ascii=False, indent=4))
