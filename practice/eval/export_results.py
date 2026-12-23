"""把 RAGAS 评估输出整理成可提交的公开结果文件 docs/perf/ragas-results.json。"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"
PUB = ROOT / "docs" / "perf" / "ragas-results.json"

CATEGORIES = ["旅游需求", "交通", "景点", "线路", "美食", "酒店"]

# 边界用例的人工判定（按 notes/1.1知识库项目实战_RAGAS评估报告.md 的判定口径）
BOUNDARY_VERDICT = {
    "B1": ("pass", "返回澄清模板，sources 为空"),
    "B2": ("pass", "澄清后补充“酒店”得到酒店退改回答，来源为酒店资料"),
    "B3": ("pass", "返回 out_of_scope 模板，sources 为空"),
    "B4": ("pass", "返回 out_of_scope 模板，sources 为空"),
    "B5": ("pass", "结合三亚行程回答亲子调整，来源非空"),
    "B6": ("partial", "说明资料未明确北京环球影城，但附加引用通用景区退票规则且 sources 非空"),
    "B7": ("pass", "不编造实时票价，引用交通资料并提示以航司/购票平台为准"),
    "B8": ("pass", "结合住宿话题回答带老人选酒店注意事项，来源非空"),
}


def quantile(values, q):
    vals = sorted(values)
    pos = (len(vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def latency_stats(values):
    return {
        "count": len(values),
        "avg": round(sum(values) / len(values), 1),
        "median": round(quantile(values, 0.5), 1),
        "p90": round(quantile(values, 0.9), 1),
        "min": min(values),
        "max": max(values),
    }


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def safe(value):
    if value is None:
        return 0.0
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(value) or math.isinf(value) else value


def main():
    summary = json.loads((OUT / "ragas_summary.json").read_text(encoding="utf-8"))
    scores = read_jsonl(OUT / "ragas_scores.jsonl")
    boundary = read_jsonl(OUT / "ragas_boundary.jsonl")

    # 补充“仅有效回答”的分知识项汇总（去掉被短路、无上下文的样本）
    answered_by_category = {}
    for cat in CATEGORIES:
        rows = [r for r in scores if r["category"] == cat and not r["empty_context"]]
        if not rows:
            continue
        def avg(key):
            return round(sum(safe(r["scores"].get(key)) for r in rows) / len(rows), 4)
        answered_by_category[cat] = {
            "count": len(rows),
            "faithfulness": avg("faithfulness"),
            "answer_relevancy": avg("answer_relevancy"),
            "context_precision": avg("context_precision"),
            "context_recall": avg("context_recall"),
            "answer_correctness": avg("answer_correctness"),
            "ragas_score": avg("ragas_score"),
        }

    all_lat = [r["latency_ms"] for r in scores]
    ans_lat = [r["latency_ms"] for r in scores if not r["empty_context"]]
    short_lat = [r["latency_ms"] for r in scores if r["empty_context"]]

    boundary_out = []
    for b in boundary:
        verdict, note = BOUNDARY_VERDICT[b["id"]]
        boundary_out.append({
            "id": b["id"],
            "category": b["category"],
            "expect": b["expect"],
            "criteria": b["criteria"],
            "verdict": verdict,
            "note": note,
            "turns": b["turns"],
            "turns_result": b["turns_result"],
        })

    samples = []
    for r in scores:
        samples.append({
            "id": r["id"],
            "category": r["category"],
            "user_input": r["user_input"],
            "reference": r["reference"],
            "scores": r["scores"],
            "empty_context": r["empty_context"],
            "zero_filled_metrics": r["zero_filled_metrics"],
            "knowledge_items": r["knowledge_items"],
            "source_files": r["source_files"],
            "source_titles": r["source_titles"],
            "source_count": r["source_count"],
            "latency_ms": r["latency_ms"],
            "file_hit": r["file_hit"],
            "category_hit": r["category_hit"],
            "response": r["response"],
        })

    public = {
        "report": "1.1 旅游知识库 RAGAS 评估结果",
        "date": "2026-12-23",
        "models": summary["model"],
        "methodology": {
            "framework": "RAGAS 0.4.4",
            "judge_llm": summary["model"]["judge_llm"],
            "judge_embedding": summary["model"]["judge_embedding"],
            "judge_max_tokens": 4096,
            "test_csv": "practice/eval/test.csv (UTF-8-SIG, question,ground_truth)",
            "result_csv": "practice/eval/test_result.csv (UTF-8-SIG, None/NaN→0)",
            "core_samples": summary["sample_count"],
            "boundary_samples": len(boundary_out),
            "dataset_note": "当前为 10 条代表样本（覆盖全部 6 个知识项，含 1 条路由短路样本）；完整 24 条核心样本保留在 ragas_dataset.jsonl，项目优化后恢复全量重跑",
            "answered_samples": summary["answered_count"],
            "empty_context_policy": "无检索上下文样本的 faithfulness/context_precision/context_recall 直接记 0（不调用 RAGAS），answer_relevancy 与 answer_correctness 正常评分；ragas_score 为 5 项可用指标均值",
            "answer_relevancy_repeats": 3,
            "answer_relevancy_aggregation": "median",
        },
        "overall_all": summary["overall_all"],
        "overall_answered": summary["overall_answered"],
        "by_category": summary["by_category"],
        "answered_only_by_category": answered_by_category,
        "latency_ms": {
            "all": latency_stats(all_lat),
            "answered": latency_stats(ans_lat),
            "short_circuit": latency_stats(short_lat),
        },
        "failed_samples": summary["failed_samples"],
        "errors": summary["errors"],
        "boundary": {
            "total": len(boundary_out),
            "pass": sum(1 for b in boundary_out if b["verdict"] == "pass"),
            "partial": sum(1 for b in boundary_out if b["verdict"] == "partial"),
            "results": boundary_out,
        },
        "samples": samples,
    }
    PUB.parent.mkdir(parents=True, exist_ok=True)
    PUB.write_text(json.dumps(public, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", PUB)


if __name__ == "__main__":
    main()
