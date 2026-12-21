"""
导入向量库节点（g 节点）：把 f 节点算好的向量连同切片正文写进 Milvus。

流程：
    1 校验 chunks 并取向量维度
    2 集合不存在则建表（content/title/parent_title/part/file_title/item_name + 双向量）
    3 按 file_title 幂等删除旧数据（重复导入不会累积）
    4 批量插入，并把 Milvus 主键回写到 state["chunks"]
    5 更新 state

与 e 节点（商品名入库）的区别：
    e 一个文档 1 条；g 一个文档 N 条（每个切片一条），字段更多，正文要能装下 2000 汉字。
"""

import json
from pathlib import Path

from pymilvus import DataType

from config.milvus_config import milvus_config
from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import MilvusError, StateFieldError
from processor.import_processor.state import ImportGraphState
from utils.milvus_utils import escape_milvus_string, get_milvus_client


class NodeImportMilvus(BaseNode):
    """
    导入向量库节点：数据持久化
    """

    name = "node_import_milvus"

    def process(self, state: ImportGraphState):
        print("node_import_milvus is running...")

        # 1 校验
        chunks, dimension = self._step_1_check_inputs(state)

        # 2 准备集合
        client = self._step_2_prepare_collection(dimension)

        # 3 幂等清理
        self._step_3_clean_old_data(client, state.get("file_title"))

        # 4 插入
        chunks = self._step_4_insert_data(client, chunks, state.get("file_title"))

        # 5 更新 state
        state["chunks"] = chunks
        print("更新数据状态...")
        return state

    # ---------- 步骤 1：校验 ----------
    def _step_1_check_inputs(self, state: ImportGraphState):
        print("入库节点,_step_1_check_inputs...")

        chunks = state.get("chunks")
        if not chunks or not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks不能为空且必须是列表", expected_type=list)

        first = chunks[0]
        if "dense_vector" not in first or "sparse_vector" not in first:
            raise StateFieldError(
                field_name="chunks",
                message="切片里没有向量，请先跑 f 节点（node_bge_embedding）",
                expected_type=list,
            )

        dimension = len(first["dense_vector"])
        return chunks, dimension

    # ---------- 步骤 2：准备集合 ----------
    def _step_2_prepare_collection(self, dimension: int):
        print("入库节点,_step_2_prepare_collection...")

        client = get_milvus_client()
        collection_name = milvus_config.chunks_collection
        if not collection_name:
            raise MilvusError(message="chunks_collection 配置读取失败（检查 .env 的 CHUNKS_COLLECTION）")

        if not client.has_collection(collection_name):
            self._create_chunks_collection(client, collection_name, dimension)
            print(f"集合 {collection_name} 创建完成")

        return client

    # ---------- 步骤 3：幂等清理 ----------
    def _step_3_clean_old_data(self, client, file_title: str):
        print("入库节点,_step_3_clean_old_data...")

        if not file_title:
            raise StateFieldError(field_name="file_title", message="file_title不能为空", expected_type=str)

        self._clear_chunks_by_file_title(client, file_title)
        # 删除是异步的，不 flush 时马上 query 可能还看得到旧数据
        client.flush(milvus_config.chunks_collection)

    # ---------- 步骤 4：插入 ----------
    def _step_4_insert_data(self, client, chunks: list, file_title: str) -> list:
        print("入库节点,_step_4_insert_data...")

        rows = []
        for chunk in chunks:
            rows.append({
                "content": chunk.get("content", ""),
                "title": chunk.get("title", ""),
                "parent_title": chunk.get("parent_title", ""),
                # part 没填就记 0，对应"整章一块，没被长切"
                "part": int(chunk.get("part") or 0),
                "file_title": chunk.get("file_title") or file_title or "",
                "item_name": chunk.get("item_name", ""),
                "dense_vector": [float(x) for x in chunk["dense_vector"]],
                # 稀疏向量的 key 必须是 int：从 json 读回来的是字符串，这里统一转
                "sparse_vector": {int(k): float(v) for k, v in chunk["sparse_vector"].items()},
            })

        insert_result = client.insert(collection_name=milvus_config.chunks_collection, data=rows)
        client.flush(milvus_config.chunks_collection)
        insert_count = insert_result.get("insert_count", 0)
        print(f"导入模块，milvus 数据库一共插入 {insert_count} 条数据...")

        # 主键回写：返回的 ids 顺序与插入顺序一致
        insert_ids = insert_result.get("ids") or []
        for index, chunk in enumerate(chunks):
            if index < len(insert_ids):
                chunk["chunk_id"] = int(insert_ids[index])

        return chunks

    # ---------- 建表 ----------
    def _create_chunks_collection(self, client, collection_name: str, dimension: int):
        schema = client.create_schema(auto_id=True, enable_dynamic_field=False)

        schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)
        # content 是 2000 汉字左右，UTF-8 下约 6000 字节，给足 65535（Milvus 上限）
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        # 下面几个 VARCHAR 的 max_length 都是字节数，中文标题很容易超过 100
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="part", datatype=DataType.INT32)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dimension)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="IVF_FLAT",     # 兼容性比 AUTOINDEX 好，和 e 节点保持一致
            metric_type="COSINE",      # 必须与检索端一致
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

    # ---------- 幂等删除 ----------
    def _clear_chunks_by_file_title(self, client, file_title: str):
        try:
            safe_title = escape_milvus_string(file_title)
            result = client.delete(
                collection_name=milvus_config.chunks_collection,
                filter=f'file_title == "{safe_title}"',
            )
            print(f"清理旧数据：{result.get('delete_count', 0)} 条")
        except Exception as e:
            raise MilvusError(message=f"数据库清理失败：{e}", cause=e)


if __name__ == "__main__":
    setup_logging()

    output_dir = Path(__file__).resolve().parents[3] / "output" / "室内无线网关的用户手册"
    chunks_json = output_dir / "室内无线网关的用户手册_chunks_with_item.json"
    md_path = output_dir / "室内无线网关的用户手册_img.md"

    chunks = json.loads(chunks_json.read_text(encoding="utf-8"))

    # 直接单独跑 g 时，chunks 里没有向量，先本地补上（主图里这一步由 f 完成）
    from utils.embedding_utils import generate_embeddings

    texts = [f"{c.get('item_name', '')}\n{c.get('title', '')}\n{c.get('content', '')}".strip() for c in chunks]
    embeddings = generate_embeddings(texts)
    for index, chunk in enumerate(chunks):
        chunk["dense_vector"] = embeddings["dense"][index]
        chunk["sparse_vector"] = embeddings["sparse"][index]
    print("本地补齐向量完成（单独跑 g 的临时步骤）")

    init_state = {
        "file_title": "室内无线网关的用户手册",
        "chunks": chunks,
        "md_path": str(md_path),
    }

    node = NodeImportMilvus()
    response = node(init_state)

    result_chunks = response.get("chunks", [])
    print("=" * 40)
    print("入库后 chunks 数量 =", len(result_chunks))
    if result_chunks:
        print("第 1 块 chunk_id =", result_chunks[0].get("chunk_id"))
