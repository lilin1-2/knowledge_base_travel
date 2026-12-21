"""
t17：插入数据（手敲练习，内容自己填）

目标
    把你 d 节点切出来的 chunks 灌进 Milvus：
    chunks.json → 取前 8 块 → BGE-M3 编码（稠密 + 稀疏）→ float32 → insert

运行
    PYTHONPATH=. .venv/Scripts/python.exe test/testMilvus/t17_insert.py

注意路径：脚本在 test/testMilvus 下，当前工作目录不是项目根，
读 chunks.json 建议这样算项目根，别写死 "output/..."：
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    CHUNKS_JSON = PROJECT_ROOT / "output" / "室内无线网关的用户手册" / "室内无线网关的用户手册_chunks.json"

完成判据
    1. 打印出「成功插入 8 条」
    2. client.query 或 list_collections 能看到数据条数
    3. 你能解释：为什么 dense 必须 np.array(..., dtype=np.float32)

容易踩的坑
    - BGE-M3 模型路径要在你机器上真实存在（D:/ai_models/modelscope_cache/models/BAAI/bge-m3）
    - encode 返回的是 dict：dense_vecs / lexical_weights，稀疏就是 lexical_weights
    - text 字段 max_length 按字节算：2000 汉字的块 ≈ 6000 字节，字段太小会插入失败
    - metadata 是 JSON 字段，别塞 numpy 类型进去（json 序列化会炸）
"""
