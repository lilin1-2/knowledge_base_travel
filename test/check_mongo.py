"""
看一眼 MongoDB 里到底存了什么，不用学 mongo shell 的语法。

用法
----
    .venv/Scripts/python.exe test/check_mongo.py
    .venv/Scripts/python.exe test/check_mongo.py 某个session_id     # 只看这个会话

你会看到：
    1. 连的是哪个库、哪个集合
    2. 一共有多少条消息
    3. 最近 5 条长什么样（session_id / role / text / ts 时间）
    4. 集合上有哪些索引

为什么不用装 mongosh / Compass
----------------------------
项目里所有读写都走 utils/mongo_history_utils.py 封装好的函数，
业务代码里不会出现一句 mongo 查询语句。所以"了解数据结构"比"会敲命令"有用得多。
"""

import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from processor.import_processor.base import setup_logging


def main():
    setup_logging()
    session_id = sys.argv[1] if len(sys.argv) > 1 else None

    try:
        from utils.mongo_history_utils import get_history_mongo_tool
    except Exception as e:
        print("连接失败，先检查 .env 里的 MONGO_URL / MONGO_DB_NAME：")
        print(f"  {type(e).__name__}: {e}")
        return

    tool = get_history_mongo_tool()
    collection = tool.chat_message

    print("=" * 70)
    print(f"库：{tool.db_name}    集合：chat_message")
    print("=" * 70)

    query = {"session_id": session_id} if session_id else {}
    total = collection.count_documents(query)
    print(f"条数：{total}" + (f"（session_id={session_id}）" if session_id else ""))

    # 索引：看出"按会话取最近几条"为什么快
    print("\n索引：")
    for name, info in collection.index_information().items():
        print(f"  {name}: {info.get('key')}")

    # 最近 5 条：倒序取，看得更直观
    print("\n最近 5 条（新的在前）：")
    docs = list(collection.find(query).sort("ts", -1).limit(5))
    if not docs:
        print("  （空。跑一下 utils/mongo_history_utils.py 的 __main__ 就有了）")
        return

    for d in docs:
        ts = d.get("ts")
        when = datetime.fromtimestamp(ts).strftime("%m-%d %H:%M:%S") if ts else "无"
        text = (d.get("text") or "").replace("\n", " ")
        print(f"\n  [{when}] {d.get('role', '?'):<9} session={d.get('session_id')}")
        print(f"    text      = {text[:60]}")
        if d.get("rewritten_query"):
            print(f"    rewritten = {d['rewritten_query'][:60]}")
        if d.get("item_names"):
            print(f"    item_names= {d['item_names']}")
        print(f"    _id       = {d.get('_id')}  ({type(d.get('_id')).__name__})")

    print("\n观察点：")
    print("  · _id 是 ObjectId 对象，不是字符串 → 所以 save_chat_message 里要 ObjectId(message_id) 转换")
    print("  · ts 是 float 时间戳 → 排序靠它，索引 (session_id, ts) 就是为这个建的")
    print("  · item_names 是数组 → 这是文档库比关系库省事的地方")


if __name__ == "__main__":
    main()
