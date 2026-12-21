"""
混合向量化节点（f 节点）：把切片变成 BGE-M3 的稠密 + 稀疏向量。

只做向量化，不碰数据库：
    chunks → 分批（embedding_batch_size）→ 编码 → 每个 chunk 写回
    chunk["dense_vector"]  (list[float], 1024 维)
    chunk["sparse_vector"] (dict[int, float])

向量留在内存里交给 g 节点入库。不写 json 备份的原因：
    ① e 节点已经备份过带 item_name 的切片，业务数据有底；
    ② json 会把稀疏向量的 int key 变成字符串，读回来还得转，容易踩坑。
"""

import json
from pathlib import Path

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from utils.embedding_utils import generate_embeddings


class NodeBGEEmbedding(BaseNode):
    """
    混合向量化节点：使用 BGE-M3 模型将文本转换为向量
    """

    name = "node_bge_embedding"

    def process(self, state: ImportGraphState):
        print("node_bge_embedding is running...")

        # 1 参数检查
        chunks = self._step_1_validate_chunks(state)

        # 2 生成向量（分批）
        output_chunks = self._step_2_generate_embeddings(chunks)

        # 3 更新 state
        print("更新state...")
        state["chunks"] = output_chunks
        return state

    # ---------- 步骤 1：参数检查 ----------
    def _step_1_validate_chunks(self, state: ImportGraphState) -> list:
        print("向量化节点,_step_1_validate_chunks ...")

        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)
        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks类型错误", expected_type=list)
        return chunks

    # ---------- 步骤 2：向量化 ----------
    def _step_2_generate_embeddings(self, chunks: list) -> list:
        print("向量化节点,_step_2_generate_embeddings ...")

        batch_size = self.config.embedding_batch_size  # 读配置，别硬编码
        total = len(chunks)
        output_chunks = []

        for start in range(0, total, batch_size):
            batch = chunks[start:start + batch_size]

            # 参与向量化的文本：主体名 + 章节标题 + 正文
            # （主体名和标题放前面，能显著提升"按设备名/章节名"命中的概率）
            texts = []
            for chunk in batch:
                item_name = chunk.get("item_name", "")
                title = chunk.get("title", "")
                content = chunk.get("content", "")
                texts.append(f"{item_name}\n{title}\n{content}".strip())

            embeddings = generate_embeddings(texts)

            for index, chunk in enumerate(batch):
                item = chunk.copy()  # 不改原对象
                item["dense_vector"] = embeddings["dense"][index]    # list[float]
                item["sparse_vector"] = embeddings["sparse"][index]  # dict[int, float]
                output_chunks.append(item)

            print(f"已向量化 {min(start + batch_size, total)}/{total} 块")

        return output_chunks


if __name__ == "__main__":
    setup_logging()

    output_dir = Path(__file__).resolve().parents[3] / "output" / "室内无线网关的用户手册"
    chunks_json = output_dir / "室内无线网关的用户手册_chunks_with_item.json"
    md_path = output_dir / "室内无线网关的用户手册_img.md"

    chunks = json.loads(chunks_json.read_text(encoding="utf-8"))
    init_state = {
        "file_title": "室内无线网关的用户手册",
        "chunks": chunks,
        "md_path": str(md_path),
    }

    node = NodeBGEEmbedding()
    response = node(init_state)

    result_chunks = response.get("chunks", [])
    print("=" * 40)
    print("chunks 数量 =", len(result_chunks))
    if result_chunks:
        first = result_chunks[0]
        print("第 1 块 dense 维度 =", len(first["dense_vector"]))
        print("第 1 块 sparse 词数 =", len(first["sparse_vector"]))
        print("第 1 块 sparse key 类型 =", type(next(iter(first["sparse_vector"]))).__name__)
