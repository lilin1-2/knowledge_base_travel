from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState


class NodeRrf(NodeBase):
    name: str = "node_rrf"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """

        print("rrf算法融合 is running ...")

        # 1 获得参数(向量路，假设性路)
        # 联网结果不在这里融：它只有 3 条、没有稳定的 chunk_id，进 RRF 只会挤占名额；
        # 统一交给 f 节点和 rrf_chunks 一起合并，再由 rerank 重新打分
        embedding_chunks = state.get("embedding_chunks") or []
        hyde_embedding_chunks = state.get("hyde_embedding_chunks") or []

        # 2 合并参数(向量路+假设性路)
        # 注意：b/c 返回的已经是扁平 dict，不需要再取 entity 这一层
        # 权重只按比例生效，(1.0, 1.0) 与 (0.5, 0.5) 等价
        rrf_inputs = [
            (embedding_chunks, 1.0, "local"),
            (hyde_embedding_chunks, 1.0, "local"),
        ]

        # 3 融合函数(合并参数)
        rrf_merge_results = self._rrf_merge(rrf_inputs)  # 按照rrf融合分数降序排序的doc结果
        rrf_chunks = [doc for doc, _ in rrf_merge_results]  # 只取doc列表，后续节点直接可以循环使用

        # 4 结果处理
        print(f"RRF 融合后保留 {len(rrf_chunks)} 条")
        return {"rrf_chunks": rrf_chunks}

    # 融合函数
    def _rrf_merge(self, rrf_inputs, k: int = 60, max_results: int = 5):
        chunk_scores = {}
        chunk_data = {}

        for chunks, weight, source in rrf_inputs:
            for rank, chunk in enumerate(chunks):
                # 联网结果没有 chunk_id，用 url 兜底，否则所有网页会被当成同一条合并掉
                chunk_id = chunk.get("chunk_id") or chunk.get("url")
                if not chunk_id:
                    continue

                # 统一字段：g 节点读 content / source，网页结果要补上
                doc = dict(chunk)
                doc["source"] = doc.get("source") or source
                if not doc.get("content"):
                    doc["content"] = doc.get("snippet") or ""

                # RRF 只看名次不看原始分数，所以三路分数尺度不同也无所谓
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + weight / (k + rank + 1)
                chunk_data.setdefault(chunk_id, doc)

        # 未按score排序的文档
        unsorted_score_results = [(chunk_data[cid], score) for cid, score in chunk_scores.items()]

        # 按score排序
        score_results = sorted(
            unsorted_score_results,
            key=lambda x: x[1],
            reverse=True
        )

        return score_results[:max_results] if max_results else score_results


if __name__ == '__main__':
    # 模拟两路检索结果（b/c 返回扁平 dict；联网结果由 f 节点负责合并）
    mock_state = {
        "embedding_chunks": [
            {"chunk_id": "chunk_1", "content": "向量搜索结果#1", "title": "手册A"},
            {"chunk_id": "chunk_2", "content": "向量搜索结果#2", "title": "手册A"},
            {"chunk_id": "chunk_3", "content": "向量搜索结果#3", "title": "手册B"},
        ],
        "hyde_embedding_chunks": [
            {"chunk_id": "chunk_1", "content": "HyDE搜索结果#1", "title": "手册A"},
            {"chunk_id": "chunk_4", "content": "HyDE搜索结果#2", "title": "手册C"},
            {"chunk_id": "chunk_2", "content": "HyDE搜索结果#3", "title": "手册A"},
        ],
    }

    node_rrf = NodeRrf()
    result = node_rrf(mock_state)

    for doc in result["rrf_chunks"]:
        print(f"[{doc['source']}] {doc.get('chunk_id') or doc.get('url')} | {doc.get('title')} | {doc['content'][:20]}")
