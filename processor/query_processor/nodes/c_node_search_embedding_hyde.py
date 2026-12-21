import json

from config.milvus_config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.search_embedding_hyde import HYDE_PROMPT
from processor.query_processor.state import QueryGraphState
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search


class NodeSearchEmbeddingHyde(NodeBase):
    name: str = "node_search_embedding_hyde"

    # 假设文档不是越长越好：太长会把 query 本身淹没，也浪费 embedding 预算
    MAX_HYDE_CHARS = 600

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑：先让 AI 对 rewritten_query 做补充扩展（假设性回答），
        再用"问题 + 假设回答"去向量检索。

        为什么要这一步：用户问"怎么安装"，文档里写的是"安装步骤 1/2/3"。
        问题缺词，直接检索召回差；先让模型编一段"像答案的文本"，
        它用的词更接近文档措辞 → 召回率上升。

        读：rewritten_query、item_names
        写：hyde_embedding_chunks、hyde_doc
        """
        print("假设性问题向量检索 is running ...")

        # 0 获取参数
        item_names = state.get("item_names") or []
        rewritten_query = state.get("rewritten_query") or ""
        if not rewritten_query.strip():
            print("rewritten_query 为空，跳过 HyDE 检索")
            return {"hyde_embedding_chunks": [], "hyde_doc": ""}

        # 1 大模型生成假设性文档
        hyde_doc = self._step_1_create_embedding_hyde_doc(rewritten_query)
        print(f"hyde_doc 生成完成，长度={len(hyde_doc)}")

        # 2 用"问题 + 假设文档"做向量检索
        chunks = self._step_2_search_embedding_hyde(
            rewritten_query=rewritten_query,
            hyde_doc=hyde_doc,
            item_names=item_names,
        )
        print(f"HyDE 检索命中 {len(chunks)} 条")

        # 3 结果解析（hyde_doc 也写回 state，方便回溯"这个模型编了什么"）
        return {"hyde_embedding_chunks": chunks, "hyde_doc": hyde_doc}

    # 步骤1-生成假设性文档
    def _step_1_create_embedding_hyde_doc(self, rewritten_query: str) -> str:
        print("假设性文档节点，_step_1_create_embedding_hyde_doc ...")

        ai_client = get_llm_client()
        hyde_prompt = HYDE_PROMPT.format(rewritten_query=rewritten_query)
        hyde_doc = ai_client.invoke(hyde_prompt).content or ""

        # 模型偶尔会跑飞写一大段，截断防止 embedding 上下文被它占满
        return hyde_doc.strip()[: self.MAX_HYDE_CHARS]

    # 步骤2-假设性搜索
    def _step_2_search_embedding_hyde(
        self,
        rewritten_query: str,
        hyde_doc: str,
        item_names: list,
    ) -> list:
        # 拼接上下文：问题 + 假设答案
        embedding_context = f"{rewritten_query}\n{hyde_doc}".strip()

        # 向量化
        embeddings = generate_embeddings([embedding_context])
        dense_vector = embeddings["dense"][0]
        sparse_vector = embeddings["sparse"][0]

        # 标量过滤：多个商品名是"或"关系；没有名字时不过滤
        expr = (
            f"item_name in {json.dumps(item_names, ensure_ascii=False)}"
            if item_names
            else None
        )

        # 检索
        milvus_client = get_milvus_client()
        reqs = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            expr=expr,
            limit=10,
        )
        response = hybrid_search(
            client=milvus_client,
            collection_name=milvus_config.chunks_collection,
            reqs=reqs,
            ranker_weights=(0.8, 0.2),
            norm_score=True,   # 稠密 COSINE 与稀疏 IP 量级不同，不归一化权重会失效
            limit=10,
            output_fields=["chunk_id", "content", "item_name", "title", "file_title"],
        )

        # 拍平成扁平 dict（与 b 节点输出结构保持一致，e 节点才好融合）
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

        return chunks


if __name__ == "__main__":
    init_state = {
        "item_names": ["HUAWEIMateBookB5-330笔记本电脑"],
        "rewritten_query": "你好，帮我查询一下b5电脑的安装流程?",
    }
    response = NodeSearchEmbeddingHyde().process(init_state)
    print("=" * 60)
    print(json.dumps(response, ensure_ascii=False, indent=4))
