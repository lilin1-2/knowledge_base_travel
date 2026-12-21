from typing import Dict, Any

from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from utils.reranker_http_utils import rerank_documents


class NodeRerank(NodeBase):
    """
    节点功能：把 e 的本地 RRF 结果和 d 的联网结果合并，交给 rerank 模型统一打分，
    再按"断崖"（分数突然掉一截的位置）截断，只保留和问题真正相关的文档
    """

    name: str = "node_rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        print("结果重排序 is running ...")

        # 1 合并多来源文档（本地 RRF 结果 + 联网结果）
        merged_docs: list[Dict[str, Any]] = self._step_1_merge_multi_source_docs(state)

        # 2 重排序
        reranked_docs: list[Dict[str, Any]] = self._step_2_rerank_merged_docs(state, merged_docs)

        # 3 断崖截断
        cutoff_docs = self._step_3_cliff_cutoff(reranked_docs)

        # 4 更新 state（只返回增量，和 b/c/e 的写法统一）
        print(f"重排序后保留 {len(cutoff_docs)} 条")
        return {"reranked_docs": cutoff_docs}

    # 步骤1-多来源文档合并
    def _step_1_merge_multi_source_docs(self, state):
        print("重排序节点,_step_1_merge_multi_source_docs...")
        final_docs = []
        rrf_chunks = state.get("rrf_chunks") or []
        web_search_docs = state.get("web_search_docs") or []

        # 本地 RAG 搜索结果（e 节点 RRF 融合后的扁平文档）
        for rrf in rrf_chunks:
            final_docs.append({
                "content": rrf.get("content") or "",
                "title": rrf.get("title") or rrf.get("file_title") or rrf.get("item_name"),
                "chunk_id": rrf.get("chunk_id"),
                "url": None,
                "source": "local",
            })

        # 网络搜索结果（d 节点返回 url/title/snippet）
        for web_search_doc in web_search_docs:
            final_docs.append({
                "content": web_search_doc.get("snippet") or "",
                "title": web_search_doc.get("title"),
                "chunk_id": None,
                "url": web_search_doc.get("url"),
                "source": "web",
            })

        return final_docs

    # 步骤2-重排序
    def _step_2_rerank_merged_docs(self, state, merged_docs):
        print("重排序节点,_step_2_rerank_merged_docs，调用重排序模型重新打分...")
        # 1 参数配置
        rewritten_query = state.get("rewritten_query") or ""
        # 空内容不送 rerank：既浪费 token，也容易被模型打成低分
        contents = [doc.get("content") or "" for doc in merged_docs]

        # 没有任何文档时直接返回，别拿空列表去调接口
        if not merged_docs:
            return []

        # 2 调用模型
        rerank_scores = rerank_documents(rewritten_query, contents)

        # 3 对应文档和得分，按分数降序
        scored_docs = [{**doc, "score": score} for doc, score in zip(merged_docs, rerank_scores)]
        return sorted(scored_docs, key=lambda x: x["score"], reverse=True)

    # 步骤3-断崖测试
    def _step_3_cliff_cutoff(self, reranked_docs):
        print("重排序节点,_step_3_cliff_cutoff，断崖测试，丢弃低分段文档...")
        if not reranked_docs:
            return []

        upper_bound = min(10, len(reranked_docs))  # 最多采信的文档数量
        lower_bound = min(3, len(reranked_docs))   # 至少采信的文档数量

        # 寻找断崖点：从第 lower_bound 名开始，和下一名比分差
        cutoff_pos = lower_bound
        for index in range(lower_bound - 1, upper_bound - 1):
            current_score = reranked_docs[index]["score"]
            next_score = reranked_docs[index + 1]["score"]

            # 绝对分差
            abs_gap = current_score - next_score
            # 相对分差
            rel_gap = abs_gap / (abs(current_score) + 1e-6)

            # 断崖：绝对分差够大，或者相对掉分够多
            if abs_gap >= 0.5 or rel_gap >= 0.25:
                cutoff_pos = index + 1
                break

        return reranked_docs[:cutoff_pos]


if __name__ == "__main__":
    mock_state = {
        "rewritten_query": "怎么测这块主板的短路问题？",
        "rrf_chunks": [
            {
                "chunk_id": "local_1",
                "item_name": "主板维修手册",
                "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"
            },
            {
                "chunk_id": "local_2",
                "item_name": "闲聊",
                "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"
            },
        ],
        "web_search_docs": [
            {
                "url": "https://example.com/repair",
                "title": "短路查修指南",
                "snippet": "主板通电前先打各主供电电感对地阻值，阻值偏低就是短路。"
            },
            {
                "url": "https://example.com/news",
                "title": "科技新闻",
                "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"
            },
        ],
    }

    result = NodeRerank()(mock_state)
    for doc in result["reranked_docs"]:
        print(f"[{doc['source']}] {doc.get('title')} | score={doc['score']:.4f} | {doc['content'][:24]}")
