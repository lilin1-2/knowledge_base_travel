"""
t16：建集合（手敲练习，内容自己填）

目标
    用 pymilvus 建一张能同时存「稠密向量 + 稀疏向量 + 原文 + 元数据」的表。

运行（PyCharm 右键 Run 也可以，Run 配置会把项目根加进 sys.path）
    PYTHONPATH=. .venv/Scripts/python.exe test/testMilvus/t16_my_collection.py

完成判据
    1. 终端能打印出集合列表，里面有你自己起的名字（建议 kb_test，别用 demo_collection）
    2. 重复跑第二遍不报错（要么 drop 重建，要么 has_collection 判断）
    3. 你能说出这 4 个字段各自的 datatype，以及两个索引的 index_type / metric_type

容易踩的坑
    - uri 别抄老师的 192.168.222.99，用你 .env 里那个（192.168.10.100）
    - vector 维度必须是 1024（BGE-M3 输出维度），写错后面插入必失败
    - 建索引用的 metric_type，检索时要用同一个
"""
from pymilvus import MilvusClient, DataType

URL = "http://192.168.10.100:19530"
COLLECTION = "kb_test"
DIM = 1024


def get_milvus_client() -> MilvusClient:
    return MilvusClient(uri=URL)


def build_schema():
    schema = MilvusClient.create_schema(auto_id=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIM)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("text", DataType.VARCHAR, max_length=8192)
    schema.add_field("metadata", DataType.JSON)
    return schema

def build_index():
        index = MilvusClient.prepare_index_params()
        index.add_index(field_name="vector", index_type="HNSW",metric_type="L2",
                        params={"M": 16, "efConstruction": 200})
        index.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX",
                        metric_type="IP")
        return index

def create_collection(client: MilvusClient):
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        schema=build_schema(),
        index_params=build_index(),
    )

if __name__ == "__main__":
    client = get_milvus_client()
    create_collection(client)
    print(client.list_collections())












