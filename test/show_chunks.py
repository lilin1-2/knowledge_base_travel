"""
看 chunks 的效果：把 JSON 变成「人看得懂的报告 + 可预览的 md」。

用法（项目根目录下）：
    PYTHONPATH=. .venv/Scripts/python.exe test/show_chunks.py
    PYTHONPATH=. .venv/Scripts/python.exe test/show_chunks.py <某个_chunks.json 的路径>

产出：
    1. 终端打印一张表：块号 / 标题 / 字数 / 图数 / 代码块数 / 开头 50 字
    2. 同目录生成 <文件名>_preview.md，用 PyCharm 打开就能预览切块边界
"""

import json
import re
import sys
from pathlib import Path

DEFAULT_JSON = (
    Path(__file__).resolve().parents[1]
    / "output"
    / "室内无线网关的用户手册"
    / "室内无线网关的用户手册_chunks.json"
)


def strip_title(content: str, title: str) -> str:
    """去掉块内容开头那一行标题，看正文更清楚"""
    body = content
    if title and body.lstrip().startswith(title):
        body = body[body.find(title) + len(title):]
    return body.strip()


def main():
    json_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_JSON
    if not json_path.exists():
        raise SystemExit(f"找不到文件：{json_path}")

    chunks = json.loads(json_path.read_text(encoding="utf-8"))
    print(f"文件：{json_path}")
    print(f"块数：{len(chunks)}")
    print("=" * 100)

    # 表格头
    header = f"{'#':>2} | {'字数':>5} | {'图':>2} | {'码':>2} | 标题"
    print(header)
    print("-" * 100)

    preview_lines = [f"# 切块预览：{json_path.stem}", ""]
    total = 0

    for i, c in enumerate(chunks, start=1):
        title = c.get("title", "")
        content = c.get("content", "")
        n_img = content.count("![")
        n_code = len(re.findall(r"^```", content, flags=re.M)) // 2
        body = strip_title(content, title)
        total += len(content)

        print(f"{i:>2} | {len(content):>5} | {n_img:>2} | {n_code:>2} | {title}")
        first_line = body.split("\n")[0][:50] if body else "(空)"
        print(f"   └─ {first_line}")

        preview_lines += [
            f"## 块 {i} · {title}",
            "",
            f"> 字数 {len(content)} ｜ 图片 {n_img} 张 ｜ 代码块 {n_code} 段 ｜ 父标题 {c.get('parent_title', '')}",
            "",
            content,
            "",
            "---",
            "",
        ]

    print("=" * 100)
    print(f"总字数（含标题）：{total}")
    print(f"平均每块：{total // max(len(chunks), 1)} 字")

    preview_path = json_path.with_name(json_path.stem + "_preview.md")
    preview_path.write_text("\n".join(preview_lines), encoding="utf-8")
    print()
    print(f"已生成预览文件：{preview_path}")
    print("用 PyCharm 打开它，点右上角『预览』图标（或 Ctrl+Shift+P 搜索 Markdown Preview）")


if __name__ == "__main__":
    main()
