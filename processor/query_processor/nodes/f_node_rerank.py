import logging
from typing import Any, Dict

from config.travel_kb_config import MAX_CONTEXT_DOCS, RERANK_RELATIVE_CUTOFF
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from utils.reranker_http_utils import rerank_documents

logger = logging.getLogger(__name__)


class NodeRerank(NodeBase):
    """旅游知识库重排节点：合并本地 RRF 结果与可选联网结果，失败时降级取前 3 条。"""

    name: str = "node_rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        print("结果重排序 is running ...")

        # 1 合并来源：本地知识库结果 + 开启联网搜索时的网页结果
        merged_docs: list[Dict[str, Any]] = self._step_1_merge_multi_source_docs(state)

        # 2 重排序
        reranked_docs: list[Dict[str, Any]] = self._step_2_rerank_merged_docs(state, merged_docs)

        # 3 断崖截断
        cutoff_docs = self._step_3_cliff_cutoff(reranked_docs)

        print(f"重排序后保留 {len(cutoff_docs)} 条")
        return {"reranked_docs": cutoff_docs}

    def _step_1_merge_multi_source_docs(self, state):
        print("重排序节点,_step_1_merge_multi_source_docs...")
        rrf_chunks = state.get("rrf_chunks") or []
        final_docs = []

        for rrf in rrf_chunks:
            final_docs.append({
                "content": rrf.get("content") or "",
                "title": rrf.get("title") or rrf.get("file_title") or rrf.get("item_name") or "",
                "chunk_id": rrf.get("chunk_id"),
                "file_title": rrf.get("file_title") or "",
                "item_name": rrf.get("item_name") or "",
                "url": None,
                "source": "local",
            })

        seen_web = set()
        for web_doc in (state.get("web_search_docs") or []):
            if not isinstance(web_doc, dict):
                continue
            content = str(web_doc.get("snippet") or web_doc.get("content") or "").strip()
            if not content:
                continue
            url = str(web_doc.get("url") or "").strip()
            title = str(web_doc.get("title") or url or "联网搜索").strip()
            key = url or title
            if not key or key in seen_web:
                continue
            seen_web.add(key)
            final_docs.append({
                "content": content,
                "title": title,
                "chunk_id": None,
                "file_title": "",
                "item_name": "",
                "url": url,
                "source": "web",
            })
        return final_docs

    def _step_2_rerank_merged_docs(self, state, merged_docs):
        print("重排序节点,_step_2_rerank_merged_docs，调用重排序模型重新打分...")
        rewritten_query = state.get("rewritten_query") or ""
        if not merged_docs:
            return []

        contents = [doc.get("content") or "" for doc in merged_docs]
        try:
            rerank_scores = rerank_documents(rewritten_query, contents)
            if not isinstance(rerank_scores, list) or len(rerank_scores) != len(merged_docs):
                raise ValueError("重排序服务返回的分数数量与文档数量不一致")
            scored_docs = [
                {**doc, "score": score} for doc, score in zip(merged_docs, rerank_scores)
            ]
            return sorted(scored_docs, key=lambda x: x["score"], reverse=True)
        except Exception as e:
            logger.warning("Rerank 调用失败，降级取前 %s 条（score=None）：%s", MAX_CONTEXT_DOCS, e)
            fallback_docs = []
            for doc in merged_docs[:MAX_CONTEXT_DOCS]:
                fallback_docs.append({**doc, "score": None})
            return fallback_docs

    def _step_3_cliff_cutoff(self, reranked_docs):
        print("重排序节点,_step_3_cliff_cutoff，相对阈值 + 断崖测试，丢弃低分段文档...")
        if not reranked_docs:
            return []
        top_score = reranked_docs[0].get("score")
        if top_score is None:
            return reranked_docs[:MAX_CONTEXT_DOCS]

        # 1) 相对阈值：低于首条分数一定比例的尾部切片视为噪声，直接丢弃（至少保留首条）
        min_score = float(top_score) * RERANK_RELATIVE_CUTOFF
        kept = [
            doc for doc in reranked_docs[:MAX_CONTEXT_DOCS]
            if doc.get("score") is not None and float(doc["score"]) >= min_score
        ][:MAX_CONTEXT_DOCS]
        if not kept:
            kept = reranked_docs[:1]

        # 2) 断崖截断：相邻分数出现明显落差时只保留断崖前的部分
        cutoff_pos = len(kept)
        for index in range(len(kept) - 1):
            current_score = float(kept[index]["score"])
            next_score = float(kept[index + 1]["score"])
            abs_gap = current_score - next_score
            rel_gap = abs_gap / (abs(current_score) + 1e-6)
            if abs_gap >= 0.5 or rel_gap >= 0.25:
                cutoff_pos = index + 1
                break
        return kept[:cutoff_pos]


if __name__ == "__main__":
    mock_state = {
        "rewritten_query": "三亚有哪些必去景点？",
        "rrf_chunks": [
            {
                "chunk_id": "local_1",
                "file_title": "景点-三亚必去景点",
                "title": "亚龙湾",
                "item_name": "景点",
                "content": "亚龙湾是三亚必去景点之一。",
            },
            {
                "chunk_id": "local_2",
                "file_title": "景点-三亚必去景点",
                "title": "蜈支洲岛",
                "item_name": "景点",
                "content": "蜈支洲岛适合潜水和海岛游玩。",
            },
        ],
    }

    result = NodeRerank()(mock_state)
    for doc in result["reranked_docs"]:
        print(f"{doc.get('file_title')} · {doc.get('title')} | score={doc.get('score')}")
