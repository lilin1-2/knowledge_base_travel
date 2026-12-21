"""
批量导入：一次跑多个 pdf，每份跑完打印关键字段。

用法
----
右键 Run，或终端：
    .venv/Scripts/python.exe test/import_batch.py

注意
----
每份文档要走：MinerU 转 md（约 15~40s）+ 图片理解 + 切块 + 向量化 + 入库，
单份约 3~5 分钟，4 份约 15~20 分钟。中途可以随时 Ctrl+C 停，已入库的不会丢。

为什么选这几个文件
------------------
正好覆盖老师测试用的那几个商品，导入完就能测 a 节点（商品名对齐）：
    万用表RS-12的使用.pdf        -> 万用表
    hak180使用说明书.pdf         -> 烫金机/打印机
    HUAWEI MateBook B5-330 ...   -> 华为笔记本（老师测试句里有 "华为MateBookB5"）
    H3C ER2100企业级路由器 ...    -> 路由器（VLAN 那类问题）
"""

import sys
import time
from pathlib import Path

# 让脚本在任意目录下运行都能 import 到项目里的 processor
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from processor.import_processor.base import setup_logging
from processor.import_processor.main_graph import KBImportWorkflow

DOC_DIR = Path(
    r"D:\尚硅谷\安装包\资料\掌柜智库课件1015\掌柜智库课件1015\2.资料\04-设备手册汇总\doc"
)

PDFS = [
    "hak180使用说明书.pdf",
    "HUAWEI MateBook B5-330 用户指南-(WRTDZ-WFH9&WFE9,Windows11_01,zh-cn).pdf",
    "H3C ER2100企业级路由器 用户手册-6W104-整本手册.pdf",
]


def main():
    setup_logging()

    # 图只编译一次，后面每份文档都复用
    workflow = KBImportWorkflow()

    ok, failed = [], []

    for i, name in enumerate(PDFS, 1):
        pdf_path = DOC_DIR / name
        print("\n" + "#" * 72)
        print(f"[{i}/{len(PDFS)}] {name}")
        print("#" * 72)

        if not pdf_path.exists():
            print("！！文件不存在，跳过")
            failed.append((name, "文件不存在"))
            continue

        t0 = time.time()
        try:
            final_state = workflow.run({"import_file_path": str(pdf_path)})
            cost = time.time() - t0

            chunks = final_state.get("chunks") or []
            item_name = final_state.get("item_name")

            print(f"\n>>> 完成，耗时 {cost:.1f}s")
            print(f"    file_title = {final_state.get('file_title')}")
            print(f"    item_name  = {item_name or '(空，e 节点没识别出来)'}")
            print(f"    chunks     = {len(chunks)} 条")
            ok.append((name, item_name, len(chunks), cost))

        except Exception as e:
            cost = time.time() - t0
            print(f"\n>>> 失败（{cost:.1f}s）：{type(e).__name__}: {e}")
            cause = getattr(e, "cause", None)
            if cause is not None:
                print(f"    真实原因：{type(cause).__name__}: {cause}")
            failed.append((name, f"{type(e).__name__}: {e}"))

    print("\n" + "=" * 72)
    print("汇总")
    print("=" * 72)
    for name, item_name, n, cost in ok:
        print(f"[成功] {item_name or '(无商品名)':<24} {n:>3} 块  {cost:>6.0f}s  {name}")
    for name, err in failed:
        print(f"[失败] {name}")
        print(f"        {err}")

    print("\n下一步二选一：")
    print("  1) 验收数据：.venv/Scripts/python.exe test/testMilvus/inspect_milvus.py")
    print("  2) 试检索：  .venv/Scripts/python.exe processor/query_processor/main_graph.py")


if __name__ == "__main__":
    main()
