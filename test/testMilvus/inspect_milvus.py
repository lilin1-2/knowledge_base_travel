"""
看 Milvus 里到底存了什么（只读，不改任何数据）。

用法：
    PYTHONPATH=. .venv/Scripts/python.exe test/testMilvus/inspect_milvus.py
    PYTHONPATH=. .venv/Scripts/python.exe test/testMilvus/inspect_milvus.py kb_item_names
    PYTHONPATH=. .venv/Scripts/python.exe test/testMilvus/inspect_milvus.py kb_item_names 10

会打印：
    1. 所有集合名
    2. 每个集合的字段（名字、类型、维度/最大长度）
    3. 每个集合的行数
    4. 若干条样本数据（向量只显示维度，不打印 1024 个小数）
"""

import sys

from pymilvus import DataType, MilvusClient

from config.milvus_config import milvus_config

VECTOR_TYPES = {
    DataType.FLOAT_VECTOR,
    DataType.SPARSE_FLOAT_VECTOR,
    DataType.BINARY_VECTOR,
}

IGNORE_FIELDS = {"vector", "sparse_vector", "dense_vector", "chunks_vector"}


def show_fields(client: MilvusClient, collection_name: str):
    desc = client.describe_collection(collection_name=collection_name)
    print(f"  字段（{len(desc['fields'])} 个）：")
    for field in desc["fields"]:
        dtype = field["type"]
        extra = ""
        params = field.get("params") or {}
        if "dim" in params:
            extra = f" dim={params['dim']}"
        elif "max_length" in params:
            extra = f" max_length={params['max_length']}"
        flag = " (主键)" if field.get("is_primary") else ""
        print(f"    - {field['name']:<16} {str(dtype):<22}{extra}{flag}")


def show_sample(client: MilvusClient, collection_name: str, limit: int):
    rows = client.query(
        collection_name=collection_name,
        filter="",
        output_fields=["*"],
        limit=limit,
    )
    print(f"  样本（最多 {limit} 条，实际 {len(rows)} 条）：")
    if not rows:
        print("    (空)")
        return

    for i, row in enumerate(rows, start=1):
        print(f"    --- 第 {i} 条 ---")
        for key, value in row.items():
            if key in IGNORE_FIELDS or isinstance(value, list) and len(value) > 20:
                if isinstance(value, list):
                    print(f"      {key:<16} = <{len(value)} 维向量，已省略>")
                else:
                    print(f"      {key:<16} = <稀疏向量，已省略>")
                continue
            if isinstance(value, dict):
                print(f"      {key:<16} = {value}")
                continue
            text = str(value)
            print(f"      {key:<16} = {text[:80]}{'...' if len(text) > 80 else ''}")


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else None
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    client = MilvusClient(uri=milvus_config.milvus_url)
    print(f"Milvus: {milvus_config.milvus_url}")

    collections = client.list_collections()
    print(f"集合列表：{collections}\n")
    if not collections:
        raise SystemExit("一个集合都没有，说明还没跑过 e / g 节点")

    for name in collections:
        if target and name != target:
            continue

        print("=" * 70)
        print(f"集合：{name}")

        stats = client.get_collection_stats(collection_name=name)
        print(f"  行数：{stats.get('row_count')}")

        load_state = client.get_load_state(collection_name=name)
        print(f"  加载状态：{load_state}")

        show_fields(client, name)
        show_sample(client, name, limit)
        print()


if __name__ == "__main__":
    main()
