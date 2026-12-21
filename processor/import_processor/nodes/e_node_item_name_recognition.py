"""
主体识别节点（e 节点）：从切片里识别「这份文档讲的是哪个商品/设备」，并把结果写进 Milvus。

流程六步：
    1 参数校验        file_title / chunks 不能为空
    2 构建上下文      取前 k 个切片，拼成不超过 chunk_size 字的文本
    3 调用大模型      让 LLM 只回一个商品名（失败/空则用 file_title 兜底）
    4 回填数据        state["item_name"] 和每个 chunk 的 item_name，并备份 json
    5 向量化          商品名 → BGE-M3 稠密 + 稀疏
    6 存入 Milvus     幂等删除同 file_title 的旧记录，再插入 1 条

说明：本项目还没有 prompt 目录，所以两个提示词直接写在本文件顶部。
"""

import json
from pathlib import Path
from typing import List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from pymilvus import DataType

from config.milvus_config import milvus_config
from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import MilvusError, StateFieldError
from processor.import_processor.state import ImportGraphState
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import escape_milvus_string, get_milvus_client

ITEM_NAME_SYSTEM_PROMPT = (
    "你是一个严谨的商品信息识别助手。"
    "你的任务是从用户提供的文件名与正文切片中，识别出这份文档描述的商品名称。"
    "只输出商品名称本身，不要解释、不要标点修饰、不要引号。"
)

ITEM_NAME_USER_PROMPT_TEMPLATE = """请从以下信息中识别出商品名称与型号：
文件名：{file_title}

正文切片（用于辅助识别）：
{context}

要求：
1. 返回内容为字符串形式，最好是带品牌、型号和名称的完整商品名称，例如：苏泊尔5000W大功率电磁炉；
2. 返回结果只包含商品名称，不要添加任何解释或其他内容；
3. 如果无法识别商品名称，请返回空字符串。"""

# BGE-M3 稠密向量的维度，必须和建表时的 dim 一致
DENSE_DIM = 1024


class NodeItemNameRecognition(BaseNode):
    """
    主体识别节点：主体识别与标签提取
    """

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):
        print("node_item_name_recognition is running...")

        # 1 参数校验
        file_title, chunks = self._step_1_get_inputs(state)

        # 2 构建上下文
        context = self._step_2_build_context(chunks)

        # 3 模型识别（item_name）
        item_name = self._step_3_call_llm(file_title, context)
        print(f"识别到的商品名称：{item_name}")

        # 4 回填数据（chunks）
        self._step_4_update_chunks(state, chunks, item_name)

        # 5 向量化（item_name）
        dense_vector, sparse_vector = self._step_5_generate_vectors(item_name)

        # 6 存入 Milvus
        self._step_6_save_to_milvus(file_title, item_name, dense_vector, sparse_vector)

        return state

    # ---------- 步骤 1：参数校验 ----------
    def _step_1_get_inputs(self, state: ImportGraphState) -> Tuple[str, list]:
        print("node_item_name_recognition,_step_1_get_inputs is running...")

        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(
                field_name="file_title",
                message="file_title不能为空",
                expected_type=str,
            )

        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(
                field_name="chunks",
                message="chunks不能为空",
                expected_type=list,
            )
        return file_title, chunks

    # ---------- 步骤 2：构建上下文 ----------
    def _step_2_build_context(self, chunks: list) -> str:
        print("node_item_name_recognition,_step_2_build_context is running...")

        k = self.config.item_name_chunk_k          # 最多取几片
        chunk_size = self.config.item_name_chunk_size  # 拼完不超过多少字

        parts: List[str] = []
        total_chars = 0

        for index, chunk in enumerate(chunks[:k], start=1):
            chunk_title = chunk.get("title", "")
            chunk_content = chunk.get("content", "")

            piece = f"[切片{index}]\n标题:{chunk_title}\n内容:{chunk_content}"

            # 先判超长再决定加不加，避免"多塞一片再截断"
            if parts and total_chars + len(piece) > chunk_size:
                break

            parts.append(piece)
            total_chars += len(piece)

        return "\n\n".join(parts).strip()

    # ---------- 步骤 3：调用大模型 ----------
    def _step_3_call_llm(self, file_title: str, context: str) -> str:
        print("node_item_name_recognition,_step_3_call_llm is running...")

        if not context:
            return file_title

        ai = get_llm_client()
        user_prompt = ITEM_NAME_USER_PROMPT_TEMPLATE.format(file_title=file_title, context=context)
        messages = [
            SystemMessage(content=ITEM_NAME_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        response = ai.invoke(messages)
        item_name = getattr(response, "content", "") or ""
        # 去掉空白和换行，只留商品名本体
        item_name = "".join(item_name.split())

        if not item_name:
            item_name = file_title  # 兜底：识别不出来就用文件名
        return item_name

    # ---------- 步骤 4：回填数据 ----------
    def _step_4_update_chunks(self, state: ImportGraphState, chunks: list, item_name: str) -> None:
        print("node_item_name_recognition,_step_4_update_chunks is running...")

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

    # ---------- 步骤 5：向量化 ----------
    def _step_5_generate_vectors(self, item_name: str):
        print("node_item_name_recognition,_step_5_generate_vectors is running...")

        embeddings = generate_embeddings([item_name])
        dense_vector = embeddings["dense"][0]    # list[float]
        sparse_vector = embeddings["sparse"][0]  # dict[int, float]
        return dense_vector, sparse_vector

    # ---------- 步骤 6：存入 Milvus ----------
    def _step_6_save_to_milvus(self, file_title: str, item_name: str, dense_vector, sparse_vector) -> None:
        print("node_item_name_recognition,_step_6_save_to_milvus is running...")

        milvus_url = milvus_config.milvus_url
        collection_name = milvus_config.item_name_collection
        if not milvus_url or not collection_name:
            raise MilvusError(message="milvus_url 或 item_name_collection 配置读取失败")

        client = get_milvus_client()

        # 集合不存在才建表（建表才需要 schema / index_params）
        if not client.has_collection(collection_name):
            client.create_collection(
                collection_name=collection_name,
                schema=self._build_item_name_schema(client),
                index_params=self._build_item_name_index(client),
            )
            print(f"集合 {collection_name} 创建完成")

        # 幂等删除：同一份文档重复导入时，先删掉它以前写过的记录
        print("幂等性删除...")
        delete_result = client.delete(
            collection_name=collection_name,
            filter=f'file_title == "{escape_milvus_string(file_title)}"',
        )
        print(f"删除旧记录：{delete_result.get('delete_count', 0)} 条")
        # 删除默认是异步的，不 flush 时后面可能还查得到旧数据
        client.flush(collection_name)

        # 插入数据：一份文档一条记录
        print("插入数据...")
        row = {
            "file_title": file_title,
            "item_name": item_name,
            "dense_vector": [float(x) for x in dense_vector],
            # 稀疏向量的 key 必须是 int，这里兜一层转换
            "sparse_vector": {int(k): float(v) for k, v in sparse_vector.items()},
        }
        insert_result = client.insert(collection_name=collection_name, data=[row])
        client.flush(collection_name)
        print(f"插入 1 条，pk={insert_result.get('ids')}")

    @staticmethod
    def _build_item_name_schema(client):
        schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
        schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
        # VARCHAR 的 max_length 是字节数，不是字符数，中文标题很容易超 100
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=DENSE_DIM)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
        return schema

    @staticmethod
    def _build_item_name_index(client):
        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="IVF_FLAT",
            metric_type="COSINE",   # 必须与检索端一致（utils 里默认也是 COSINE）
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
        return index_params


if __name__ == "__main__":
    setup_logging()

    output_dir = Path(__file__).resolve().parents[3] / "output" / "室内无线网关的用户手册"
    chunks_json = output_dir / "室内无线网关的用户手册_chunks.json"
    md_path = output_dir / "室内无线网关的用户手册_img.md"

    chunks = json.loads(chunks_json.read_text(encoding="utf-8"))
    init_state = {
        "file_title": "室内无线网关的用户手册",
        "chunks": chunks,
        "md_path": str(md_path),
    }

    node = NodeItemNameRecognition()
    response = node(init_state)

    print("=" * 40)
    print("item_name =", response.get("item_name"))
    print("chunks 数量 =", len(response.get("chunks", [])))
