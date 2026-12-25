"""资料主题识别节点（e 节点，恢复掌柜智库原有机制）。

流程：
1. 校验 file_title、chunks；
2. 取前 k 个切片拼成上下文，调用 LLM 从文件名+正文中提取这份资料的“主题名称(item_name)”；
3. 把 item_name 写入 state 与每个 chunk，并备份 json；
4. 对 item_name 生成 BGE-M3 稠密+稀疏向量，写入 ITEM_NAME_COLLECTION（按 file_title 先删后插）；
5. 问答时 a 节点会用 item_name 集合做对齐确认，再按 item_name 过滤检索正文切片。
"""

import json
from pathlib import Path
from typing import List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from pymilvus import DataType

from config.milvus_config import milvus_config
from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import (
    EmbeddingError,
    MilvusError,
    StateFieldError,
    ValidationError,
)
from processor.import_processor.state import ImportGraphState
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import escape_milvus_string, get_milvus_client

ITEM_NAME_SYSTEM_PROMPT = (
    "你是一个严谨的旅游资料主题识别助手。"
    "你的任务是根据资料文件名和正文切片，识别这份资料的主题名称（item_name）。"
    "只输出主题名称本身，不要解释、不要引号、不要多余标点。"
)

ITEM_NAME_USER_PROMPT_TEMPLATE = """请识别下面这份旅游资料的主题名称。

要求：
1. 主题名称要能概括整份资料的主要内容，尽量简短（2-15个汉字），例如：
   三亚必去景点、三亚成都杭州山东交通指南、三亚4日游行程、三亚住宿推荐、三亚美食推荐。
2. 如果文件名带有“景点-”“交通-”等类别前缀，可以只保留具体的主题部分。
3. 如果资料涉及多个目的地，请保留能概括全部内容的主题名称。
4. 只返回主题名称，不要输出解释。

文件名：{file_title}

正文切片（辅助判断）：
{context}

主题名称："""


def _clean_item_name(raw: str) -> str:
    """去掉模型输出中的空白、引号和常见包裹符号。"""
    text = (raw or "").strip()
    text = "".join(text.split())
    text = text.strip("\"'“”‘’《》<>【】[]()（）。.，,：:")
    return text


class NodeItemNameRecognition(BaseNode):
    """资料主题识别：写入 chunks 的 item_name，并写入 ITEM_NAME_COLLECTION。"""

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):
        print("node_item_name_recognition is running...")

        # 1 参数校验
        file_title, chunks = self._step_1_get_inputs(state)

        # 2 调 LLM 识别资料主题
        context = self._step_2_build_context(chunks)
        item_name = self._step_3_call_llm(file_title, context)
        print(f"LLM 识别到的资料主题 item_name：{item_name}")

        # 3 回填 state / chunks，并备份 json
        self._step_4_update_chunks(state, chunks, item_name)

        # 4 item_name 向量化并写入 ITEM_NAME_COLLECTION
        self._step_5_save_item_name_to_milvus(item_name, file_title)
        return state

    def _step_1_get_inputs(self, state: ImportGraphState) -> Tuple[str, list]:
        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(
                node_name=self.name,
                field_name="file_title",
                message="file_title不能为空",
                expected_type=str,
            )

        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(
                node_name=self.name,
                field_name="chunks",
                message="chunks不能为空",
                expected_type=list,
            )
        return file_title, chunks

    def _step_2_build_context(self, chunks: list) -> str:
        k = getattr(self.config, "item_name_chunk_k", 3)
        chunk_size = getattr(self.config, "item_name_chunk_size", 2500)

        parts: List[str] = []
        total_chars = 0
        for index, chunk in enumerate(chunks[:k], start=1):
            chunk_title = chunk.get("title", "")
            chunk_content = chunk.get("content", "")
            piece = f"[切片{index}]\n标题:{chunk_title}\n内容:{chunk_content}"
            if parts and total_chars + len(piece) > chunk_size:
                break
            parts.append(piece)
            total_chars += len(piece)
        return "\n\n".join(parts).strip()

    def _step_3_call_llm(self, file_title: str, context: str) -> str:
        try:
            ai = get_llm_client()
            prompt = ITEM_NAME_USER_PROMPT_TEMPLATE.format(
                file_title=file_title, context=context or "（无正文切片）"
            )
            response = ai.invoke([
                SystemMessage(content=ITEM_NAME_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            raw = getattr(response, "content", "") or ""
        except Exception as e:
            print(f"调用 LLM 识别资料主题失败：{e}")
            raise ValidationError(
                message="无法识别资料主题（调用模型失败），请检查模型服务后重试",
                node_name=self.name,
            )

        item_name = _clean_item_name(raw)
        if not item_name:
            # 模型偶尔会输出带解释的长文本，尝试截取第一行/取文件名兜底
            first_line = raw.strip().splitlines()[0] if raw.strip() else ""
            item_name = _clean_item_name(first_line) or file_title
        if len(item_name) > 512:
            item_name = item_name[:512]
        if not item_name:
            raise ValidationError(
                message="无法识别资料主题，请检查资料内容后重试",
                node_name=self.name,
            )
        return item_name

    def _step_4_update_chunks(self, state: ImportGraphState, chunks: list, item_name: str) -> None:
        state["item_name"] = item_name
        for chunk in chunks:
            chunk["item_name"] = item_name

        # 备份一份带 item_name 的切片（固定文件名，重跑不会累积 _new_new_new）
        md_path = state.get("md_path")
        if not md_path:
            print("md_path 为空，跳过 json 备份")
            return

        backup_path = Path(md_path).parent / f"{state.get('file_title')}_chunks_with_item.json"
        with open(backup_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        print(f"带 item_name 的切片已备份：{backup_path}")

    # ---------- 步骤 5：item_name 向量化并写入 Milvus ----------
    def _step_5_save_item_name_to_milvus(self, item_name: str, file_title: str) -> None:
        print("开始把资料主题 item_name 向量写入 Milvus...")
        collection_name = milvus_config.item_name_collection
        if not collection_name:
            raise MilvusError(
                message="item_name_collection 配置读取失败（检查 .env 的 ITEM_NAME_COLLECTION）",
                node_name=self.name,
            )

        try:
            embeddings = generate_embeddings([item_name])
        except Exception as e:
            print(f"生成 item_name 向量失败：{e}")
            raise EmbeddingError(
                message="生成资料主题向量失败，请检查 BGE-M3 模型配置",
                node_name=self.name,
            )
        dense_vector = embeddings["dense"][0]
        sparse_vector = embeddings["sparse"][0]
        dim = len(dense_vector)

        try:
            client = get_milvus_client()
            if not client.has_collection(collection_name):
                self._create_item_name_collection(client, collection_name, dim)
                print(f"item_name 集合 {collection_name} 创建完成")

            safe_title = escape_milvus_string(file_title)
            client.delete(
                collection_name=collection_name,
                filter=f'file_title == "{safe_title}"',
            )
            client.flush(collection_name)

            row = {
                "file_title": file_title,
                "item_name": item_name,
                "dense_vector": [float(x) for x in dense_vector],
                "sparse_vector": {int(k): float(v) for k, v in sparse_vector.items()},
            }
            client.insert(collection_name=collection_name, data=[row])
            client.flush(collection_name)
            print(f"item_name 已写入 Milvus 集合 {collection_name}：{item_name}")
        except MilvusError:
            raise
        except Exception as e:
            print(f"写入 item_name 到 Milvus 失败：{e}")
            raise MilvusError(
                message="资料主题向量写入 Milvus 失败，请检查向量库服务后重试",
                node_name=self.name,
            )

    def _create_item_name_collection(self, client, collection_name: str, dim: int) -> None:
        schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
        schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="IVF_FLAT",
            metric_type="COSINE",
            params={"nlist": 128},
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={
                "inverted_index_algo": "DAAT_MAXSCORE",
                "normalize": True,
                "quantization": "none",
            },
        )
        client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params,
        )


if __name__ == "__main__":
    setup_logging()
    node = NodeItemNameRecognition()
    demo_state = {
        "file_title": "景点-三亚必去景点",
        "md_path": str(Path(__file__).resolve().parents[3] / "output" / "demo.md"),
        "chunks": [
            {"title": "必去景点清单", "content": "亚龙湾、蜈支洲岛、天涯海角。"},
        ],
    }
    result = node(demo_state)
    print(result["item_name"], result["chunks"][0]["item_name"])
