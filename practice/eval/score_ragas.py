"""用 RAGAS 0.4.4 + 百炼 qwen4-max 对采集结果计算 5 个核心指标并汇总。

运行环境：隔离评估环境 output/ragas-venv（含 ragas 0.4.4、langchain-openai、openai）
用法：
    output\\ragas-venv\\Scripts\\python.exe practice\\eval\\score_ragas.py
输入：被 .gitignore 忽略的 output/ragas_collected.jsonl（由 collect_eval_samples.py 生成）
输出：
    output/ragas_scores.jsonl   逐题指标明细（逐题完成即追加，便于断点容错）
    output/ragas_summary.json   汇总指标（整体/有效回答样本/分知识项）
    practice/eval/test_result.csv  模板格式结果（UTF-8-SIG；None/NaN 指标统一记 0）
指标：Faithfulness、AnswerRelevancy、ContextPrecision、ContextRecall、AnswerCorrectness
约定：当检索结果为空（越界/澄清/未命中）时，依赖上下文的 Faithfulness、ContextPrecision、
      ContextRecall 三项按 0 分计入，不调用 RAGAS；AnswerRelevancy、AnswerCorrectness 仍正常评估。
"""
import asyncio
import csv
import json
import logging
import math
import os
import statistics
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
logging.basicConfig(level=logging.WARNING)

from openai import AsyncOpenAI, OpenAI  # noqa: E402
from ragas.embeddings import OpenAIEmbeddings  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics.collections import (  # noqa: E402
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

COLLECTED = Path(os.getenv("EVAL_COLLECTED", ROOT / "output" / "ragas_collected.jsonl"))
BOUNDARY_COLLECTED = Path(os.getenv("EVAL_BOUNDARY_COLLECTED", ROOT / "output" / "ragas_boundary.jsonl"))
DATASET = Path(os.getenv("EVAL_DATASET", Path(__file__).resolve().parent / "ragas_dataset.jsonl"))
OUT_DIR = Path(os.getenv("EVAL_OUT_DIR", ROOT / "output"))
SCORES_OUT = OUT_DIR / "ragas_scores.jsonl"
SUMMARY_OUT = OUT_DIR / "ragas_summary.json"
TEST_CSV = Path(os.getenv("EVAL_TEST_CSV", Path(__file__).resolve().parent / "test.csv"))
RESULT_CSV = Path(os.getenv("EVAL_RESULT_CSV", Path(__file__).resolve().parent / "test_result.csv"))
BOUNDARY_CSV = Path(os.getenv("EVAL_BOUNDARY_CSV", Path(__file__).resolve().parent / "boundary_result.csv"))
BOUNDARY_COLUMNS = [
    "id", "category", "expect", "turns", "answer", "sources_count", "verdict", "verdict_note", "reviewed_at", "latency_ms",
]
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
CONCURRENCY = int(os.getenv("EVAL_CONCURRENCY", "3"))
AR_RUNS = int(os.getenv("EVAL_AR_RUNS", "3"))
RESULT_COLUMNS = [
    "question", "ground_truth", "answer", "contexts",
    "Faithfulness", "Answer Relevancy", "Answer Correctness", "Context Precision", "Context Recall",
]

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
judge_model = os.getenv("EVAL_JUDGE_MODEL", "qwen4-max")
emb_model = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
llm_max_tokens = int(os.getenv("EVAL_LLM_MAX_TOKENS", "4096"))
if not api_key:
    raise SystemExit("缺少 OPENAI_API_KEY")

sync_client = OpenAI(api_key=api_key, base_url=base_url, timeout=120, max_retries=2)
async_client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=120, max_retries=2)
llm = llm_factory(judge_model, client=sync_client, max_tokens=llm_max_tokens)
embeddings = OpenAIEmbeddings(client=async_client, model=emb_model)

faithfulness = Faithfulness(llm=llm)
answer_relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)
context_precision = ContextPrecision(llm=llm)
context_recall = ContextRecall(llm=llm)
answer_correctness = AnswerCorrectness(llm=llm, embeddings=embeddings)


def norm_score(value):
    """模板约定：指标为 None / NaN / Inf 时统一记 0。"""
    if value is None:
        return 0.0
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return value


def load_rows():
    rows = []
    with COLLECTED.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if TEST_CSV.exists():
        with TEST_CSV.open("r", encoding="utf-8-sig", newline="") as f:
            questions = [r["question"].strip() for r in csv.DictReader(f) if r.get("question")]
        by_question = {r["user_input"]: r for r in rows}
        missing = [q for q in questions if q not in by_question]
        if missing:
            raise SystemExit(f"output/ragas_collected.jsonl 缺少 test.csv 中的问题：{missing[:3]}")
        return [by_question[q] for q in questions]
    return rows


async def metric_with_retry(name, coro_fn, retries=3):
    for attempt in range(1, retries + 1):
        try:
            result = await coro_fn()
            value = getattr(result, "value", result)
            value = float(value)
            if math.isnan(value) or math.isinf(value):
                raise ValueError("metric returned NaN/Inf")
            return value, ""
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                return None, f"{type(e).__name__}: {e}"[:300]
            await asyncio.sleep(4 * attempt)


def _metric_coro(name, q, ans, ref, ctx):
    if name == "answer_relevancy":
        return answer_relevancy.ascore(user_input=q, response=ans)
    if name == "answer_correctness":
        return answer_correctness.ascore(user_input=q, response=ans, reference=ref)
    if name == "faithfulness":
        return faithfulness.ascore(user_input=q, response=ans, retrieved_contexts=ctx)
    if name == "context_precision":
        return context_precision.ascore(user_input=q, reference=ref, retrieved_contexts=ctx)
    if name == "context_recall":
        return context_recall.ascore(user_input=q, retrieved_contexts=ctx, reference=ref)
    raise ValueError(f"unknown metric: {name}")


async def _run_metrics(row, names):
    """并发执行指定指标；无上下文时依赖上下文的 3 个指标按 0 分计。"""
    q, ans, ref = row["user_input"], row["response"], row["reference"]
    ctx = [c for c in row.get("retrieved_contexts", []) if c and c.strip()]
    ctx_metrics = {"faithfulness", "context_precision", "context_recall"}
    values, errors = {}, {}
    jobs = []
    for name in names:
        if name in ctx_metrics and not ctx:
            values[name] = 0.0
        elif name == "answer_relevancy" and AR_RUNS > 1:
            # AnswerRelevancy 的 LLM 非承诺判定偶发波动（同一回答可能被判 0 或高分），
            # 对同一回答重复 AR_RUNS 次取中位数，降低单次判官波动。
            jobs.append(("answer_relevancy", lambda: _run_ar_multi(q, ans)))
        else:
            jobs.append((name, (lambda n=name: _metric_coro(n, q, ans, ref, ctx))))
    gathered = await asyncio.gather(*[metric_with_retry(name, fn) for name, fn in jobs])
    for (name, _), (value, err) in zip(jobs, gathered):
        values[name] = value
        if err:
            errors[name] = err
    return values, errors


async def _run_ar_multi(q, ans):
    """并发重复评估 AnswerRelevancy 并返回中位数。"""
    runs = await asyncio.gather(*[
        metric_with_retry("answer_relevancy", lambda: _metric_coro("answer_relevancy", q, ans, "", []))
        for _ in range(AR_RUNS)
    ])
    valid = [v for v, err in runs if v is not None]
    if valid:
        return statistics.median(valid)
    raise ValueError(runs[0][1] if runs else "no runs")


async def _score_row_impl(row, sem):
    async with sem:
        q, ans, ref = row["user_input"], row["response"], row["reference"]
        ctx = [c for c in row.get("retrieved_contexts", []) if c and c.strip()]
        empty_ctx = not ctx
        values, errors = await _run_metrics(row, METRICS)
        scores = {m: values.get(m) for m in METRICS}
        scores["ragas_score"] = sum(norm_score(scores[m]) for m in METRICS) / len(METRICS)
        out = {
            "id": row["id"],
            "category": row["category"],
            "user_input": q,
            "response": ans,
            "reference": ref,
            "source_files": [s.get("file_title", "") for s in row.get("sources", [])],
            "source_titles": [s.get("title", "") for s in row.get("sources", [])],
            "knowledge_items": row.get("knowledge_items", []),
            "file_hit": row.get("file_hit", False),
            "category_hit": row.get("category_hit", False),
            "latency_ms": row.get("latency_ms"),
            "source_count": len(row.get("sources", [])),
            "context_count": len(ctx),
            "empty_context": empty_ctx,
            "zero_filled_metrics": ["faithfulness", "context_precision", "context_recall"] if empty_ctx else [],
            "scores": scores,
            "errors": errors,
        }
        return out


async def _rescore_failed(existing, raw_row, sem):
    """只补跑昨日失败（None）的指标，并保留已有正常指标分数。"""
    async with sem:
        failed = [m for m in METRICS if existing["scores"].get(m) is None]
        if not failed:
            return existing
        values, errors = await _run_metrics(raw_row, failed)
        scores = dict(existing["scores"])
        errs = dict(existing.get("errors", {}))
        for name in failed:
            if errors.get(name):
                errs[name] = errors[name]
            else:
                scores[name] = values[name]
                errs.pop(name, None)
        scores["ragas_score"] = sum(norm_score(scores.get(m)) for m in METRICS) / len(METRICS)
        existing["scores"] = scores
        existing["errors"] = errs
        return existing


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def percentile(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summarize(rows, collected):
    def agg(items):
        out = {"count": len(items)}
        for m in METRICS:
            out[m] = mean([norm_score(r["scores"].get(m)) for r in items])
        out["ragas_score"] = mean([norm_score(r["scores"].get("ragas_score")) for r in items])
        out["file_hit_rate"] = round(sum(1 for r in items if r.get("file_hit")) / len(items), 4) if items else None
        out["category_hit_rate"] = round(sum(1 for r in items if r.get("category_hit")) / len(items), 4) if items else None
        out["answer_rate"] = round(sum(1 for r in items if r.get("source_count", 0) > 0) / len(items), 4) if items else None
        return out

    answered = [r for r in rows if r.get("source_count", 0) > 0]
    by_cat = {}
    for cat in ["旅游需求", "交通", "景点", "线路", "美食", "酒店"]:
        by_cat[cat] = agg([r for r in rows if r["category"] == cat])
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms")]
    return {
        "model": {"judge_llm": judge_model, "judge_embedding": emb_model, "ragas_version": "0.4.4"},
        "sample_count": len(rows),
        "answered_count": len(answered),
        "overall_all": agg(rows),
        "overall_answered": agg(answered),
        "by_category": by_cat,
        "latency_ms": {"avg": round(sum(lat) / len(lat), 1) if lat else None,
                       "median": round(percentile(lat, 0.5), 1) if lat else None,
                       "p90": round(percentile(lat, 0.9), 1) if lat else None},
        "failed_samples": [
            {"id": r["id"], "category": r["category"], "question": r["user_input"],
             "knowledge_items": r.get("knowledge_items", []), "source_count": r.get("source_count", 0)}
            for r in rows if r.get("source_count", 0) == 0
        ],
        "errors": {r["id"]: r["errors"] for r in rows if r.get("errors")},
    }


def load_boundary():
    """读取边界用例采集结果，并合并 ragas_dataset.jsonl 中的人工判定（verdict/verdict_note）。"""
    if not BOUNDARY_COLLECTED.exists():
        return []
    verdicts = {}
    if DATASET.exists():
        for line in DATASET.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("type") == "boundary":
                verdicts[item["id"]] = item
    rows = []
    for line in BOUNDARY_COLLECTED.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        b = json.loads(line)
        meta = verdicts.get(b["id"], {})
        results = b.get("turns_result") or []
        last = results[-1] if results else {}
        rows.append({
            "id": b["id"],
            "category": b.get("category", ""),
            "expect": b.get("expect", ""),
            "criteria": b.get("criteria", ""),
            "turns": b.get("turns") or [],
            "answer": last.get("response", ""),
            "sources_count": len(last.get("sources") or []),
            "latency_ms": sum(int(r.get("latency_ms") or 0) for r in results),
            "verdict": meta.get("verdict") or "unreviewed",
            "verdict_note": meta.get("verdict_note") or b.get("verdict_note") or "",
            "reviewed_at": meta.get("reviewed_at") or b.get("reviewed_at") or "",
            "turns_result": results,
        })
    return rows


def summarize_boundary(boundary):
    total = len(boundary)
    passed = sum(1 for b in boundary if b["verdict"] == "pass")
    partial = sum(1 for b in boundary if b["verdict"] == "partial")
    failed = sum(1 for b in boundary if b["verdict"] == "fail")
    unreviewed = total - passed - partial - failed
    return {
        "total": total,
        "pass": passed,
        "partial": partial,
        "fail": failed,
        "unreviewed": unreviewed,
        "pass_rate": round(passed / total, 4) if total else None,
        "effective_pass_rate": round((passed + partial) / total, 4) if total else None,
        "results": [
            {k: b[k] for k in ("id", "category", "expect", "criteria", "verdict", "verdict_note", "reviewed_at",
                               "turns", "sources_count")}
            for b in boundary
        ],
    }


async def main():
    rows = load_rows()
    boundary = load_boundary()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    if SCORES_OUT.exists():
        with SCORES_OUT.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    existing[item["id"]] = item
    sem = asyncio.Semaphore(CONCURRENCY)
    scored = []
    started = time.time()
    for idx, row in enumerate(rows, 1):
        old = existing.get(row["id"])
        if old is None:
            result = await _score_row_impl(row, sem)
        elif any(old["scores"].get(m) is None for m in METRICS):
            result = await _rescore_failed(old, row, sem)
        else:
            result = old
        scored.append(result)
        with SCORES_OUT.open("w", encoding="utf-8") as f:
            for r in scored:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        s = result["scores"]
        print(f"[{idx}/{len(rows)}] {'补跑' if old and old is not result else ('完成' if old else '新增')} "
              f"{result['id']} {result['category']} "
              f"F={s['faithfulness']} AR={s['answer_relevancy']} CP={s['context_precision']} "
              f"CR={s['context_recall']} AC={s['answer_correctness']} RAGAS={round(s['ragas_score'], 4) if s['ragas_score'] is not None else None} "
              f"errors={result['errors']}", flush=True)
    summary = summarize(scored, rows)
    summary["boundary"] = summarize_boundary(boundary)
    summary["elapsed_seconds"] = round(time.time() - started, 1)
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    collected_by_id = {r["id"]: r for r in rows}
    with RESULT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for r in scored:
            raw = collected_by_id.get(r["id"], {})
            s = r["scores"]
            writer.writerow({
                "question": r["user_input"],
                "ground_truth": r["reference"],
                "answer": r["response"],
                "contexts": json.dumps(raw.get("retrieved_contexts") or [], ensure_ascii=False),
                "Faithfulness": round(norm_score(s.get("faithfulness")), 4),
                "Answer Relevancy": round(norm_score(s.get("answer_relevancy")), 4),
                "Answer Correctness": round(norm_score(s.get("answer_correctness")), 4),
                "Context Precision": round(norm_score(s.get("context_precision")), 4),
                "Context Recall": round(norm_score(s.get("context_recall")), 4),
            })
    with BOUNDARY_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BOUNDARY_COLUMNS)
        writer.writeheader()
        for b in boundary:
            writer.writerow({
                "id": b["id"],
                "category": b["category"],
                "expect": b["expect"],
                "turns": json.dumps(b["turns"], ensure_ascii=False),
                "answer": b["answer"],
                "sources_count": b["sources_count"],
                "verdict": b["verdict"],
                "verdict_note": b["verdict_note"],
                "reviewed_at": b["reviewed_at"],
                "latency_ms": b["latency_ms"],
            })
    print(json.dumps(summary["overall_all"], ensure_ascii=False))
    print(json.dumps(summary["overall_answered"], ensure_ascii=False))
    b = summary["boundary"]
    print(f"边界用例：共 {b['total']} 条，通过 {b['pass']}，部分通过 {b['partial']}，未通过 {b['fail']}，未判定 {b['unreviewed']}")
    print(f"输出：{SCORES_OUT} / {SUMMARY_OUT} / {RESULT_CSV} / {BOUNDARY_CSV}")


if __name__ == "__main__":
    asyncio.run(main())
