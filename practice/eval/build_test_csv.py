"""从 ragas_dataset.jsonl 生成模板格式的 test.csv（UTF-8-SIG，question,ground_truth）。

用法：
    python practice/eval/build_test_csv.py                  # 生成全部核心样本（当前 10 条）
    python practice/eval/build_test_csv.py --ids Q01,Q02,Q05
"""
import argparse
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="", help="逗号分隔的样本 ID；为空则输出全部核心样本")
    args = ap.parse_args()
    wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
    rows = [json.loads(line) for line in (BASE / "ragas_dataset.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    core = [r for r in rows if r.get("type") == "ragas" and (not wanted or r["id"] in wanted)]
    if wanted:
        missing = wanted - {r["id"] for r in core}
        if missing:
            raise SystemExit(f"未知样本 ID：{sorted(missing)}")
    out = BASE / "test.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "ground_truth"])
        writer.writeheader()
        for r in core:
            writer.writerow({"question": r["user_input"], "ground_truth": r["reference"]})
    print(f"已写入 {out}：{len(core)} 条")


if __name__ == "__main__":
    main()
