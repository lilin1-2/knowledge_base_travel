"""采集 RAGAS 评估样本与边界用例的问答结果。

运行环境：项目 .venv（需要 requests、pymilvus、python-dotenv）
用法：
    .venv\\Scripts\\python.exe practice\\eval\\collect_eval_samples.py
输出（默认写入被 .gitignore 忽略的 output/ 目录）：
    output/ragas_collected.jsonl   RAGAS 核心样本（含答案、来源、检索上下文）
    output/ragas_boundary.jsonl    边界/多轮用例（澄清、越界、未收录、多轮）
"""
import csv
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

QUERY_BASE = os.getenv("EVAL_QUERY_BASE", "http://127.0.0.1:8001")
DATASET = Path(os.getenv("EVAL_DATASET", Path(__file__).resolve().parent / "ragas_dataset.jsonl"))
TEST_CSV = Path(os.getenv("EVAL_TEST_CSV", Path(__file__).resolve().parent / "test.csv"))
OUT_DIR = Path(os.getenv("EVAL_OUT_DIR", ROOT / "output"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

USERNAME = os.getenv("EVAL_USERNAME", os.getenv("ADMIN_USERNAME", "admin"))
PASSWORD = os.getenv("EVAL_PASSWORD", os.getenv("ADMIN_PASSWORD", "admin123456"))


def load_dataset():
    """核心样本优先取自模板格式的 test.csv（question,ground_truth），其余元数据与边界用例来自 jsonl。"""
    rows = []
    with DATASET.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    core_meta = {r["user_input"]: r for r in rows if r.get("type") == "ragas"}
    boundary = [r for r in rows if r.get("type") != "ragas"]
    if not TEST_CSV.exists():
        return [r for r in rows if r.get("type") == "ragas"] + boundary
    core = []
    with TEST_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"question", "ground_truth"}.issubset(reader.fieldnames):
            raise SystemExit("test.csv 需包含 question,ground_truth 两列")
        for line_no, item in enumerate(reader, 2):
            q = (item.get("question") or "").strip()
            ref = (item.get("ground_truth") or "").strip()
            if not q or not ref:
                continue
            meta = core_meta.get(q)
            if meta is None:
                meta = {
                    "id": f"Q{line_no - 1:02d}",
                    "type": "ragas",
                    "category": "未分类",
                    "expected_files": [],
                }
            core.append({**meta, "user_input": q, "reference": ref})
    if not core:
        raise SystemExit("test.csv 没有有效样本")
    return core + boundary


def login(session):
    r = session.post(f"{QUERY_BASE}/auth/login", json={"username": USERNAME, "password": PASSWORD}, timeout=30)
    if r.status_code != 200:
        raise SystemExit(f"登录失败（{r.status_code}）：{r.text[:200]}")
    return r.json()["user"]


def ask(session, query, session_id):
    t0 = time.time()
    try:
        r = session.post(
            f"{QUERY_BASE}/query",
            json={"query": query, "session_id": session_id, "is_stream": False},
            timeout=180,
        )
        elapsed = int((time.time() - t0) * 1000)
        if r.status_code != 200:
            return {"user_input": query, "response": "", "sources": [], "knowledge_items": [],
                    "error": f"HTTP {r.status_code}: {r.text[:200]}", "latency_ms": elapsed}
        d = r.json()
        return {
            "user_input": query,
            "response": d.get("answer", ""),
            "sources": d.get("sources", []),
            "knowledge_items": d.get("knowledge_items", []),
            "error": d.get("error", ""),
            "latency_ms": elapsed,
        }
    except Exception as e:  # noqa: BLE001
        return {"user_input": query, "response": "", "sources": [], "knowledge_items": [],
                "error": f"{type(e).__name__}: {e}", "latency_ms": int((time.time() - t0) * 1000)}


def fetch_contexts(chunk_ids):
    """按 source.chunk_id 从 Milvus 取回 Top3 上下文正文。"""
    if not chunk_ids:
        return {}
    from pymilvus import Collection, connections
    conn_alias = "ragas_eval"
    connections.connect(alias=conn_alias, uri=os.getenv("MILVUS_URL"))
    try:
        col = Collection(os.getenv("CHUNKS_COLLECTION", "kb_chunks_travel"), using=conn_alias)
        col.load()
        expr = "chunk_id in [" + ",".join(str(int(x)) for x in chunk_ids) + "]"
        rows = col.query(expr=expr, output_fields=["chunk_id", "content", "title", "file_title", "item_name"],
                         using=conn_alias)
        return {int(r["chunk_id"]): r for r in rows}
    finally:
        connections.disconnect(conn_alias)


def main():
    if not (QUERY_BASE and requests.get(f"{QUERY_BASE}/health", timeout=10).status_code == 200):
        raise SystemExit("问答服务不可用，请先启动 python -m web.api.query_service")
    rows = load_dataset()
    session = requests.Session()
    user = login(session)
    print(f"已登录：{user.get('username')} ({user.get('display_name')})")
    run_id = time.strftime("%Y%m%d-%H%M%S")

    ragas_rows, boundary_rows, all_chunk_ids = [], [], set()
    for item in rows:
        sid = f"ragas-{run_id}-{item['id']}"
        turns = item["turns"] if item["type"] == "boundary" else [item["user_input"]]
        results = []
        for turn in turns:
            res = ask(session, turn, sid)
            results.append(res)
            if item["type"] == "ragas":
                all_chunk_ids.update(int(s["chunk_id"]) for s in res["sources"] if str(s.get("chunk_id", "")).lstrip("-").isdigit())
            else:
                print(f"{item['id']} [{item['category']}] {turn[:18]} -> {len(res['response'])}字 sources={len(res['sources'])}")
            time.sleep(0.2)
        if item["type"] == "ragas":
            res = results[0]
            ragas_rows.append({
                "id": item["id"], "category": item["category"], "user_input": item["user_input"],
                "reference": item["reference"], "expected_files": item.get("expected_files", []),
                "response": res["response"], "sources": res["sources"],
                "knowledge_items": res["knowledge_items"], "latency_ms": res["latency_ms"], "error": res["error"],
            })
        else:
            boundary_rows.append({
                "id": item["id"], "category": item["category"], "turns": turns,
                "turns_result": results, "expect": item.get("expect", ""), "criteria": item.get("criteria", ""),
            })
        # 清理本次评估会话，保持演示环境干净
        try:
            session.delete(f"{QUERY_BASE}/history/{sid}", timeout=15)
        except Exception:  # noqa: BLE001
            pass

    ctx_map = fetch_contexts(sorted(all_chunk_ids))
    for row in ragas_rows:
        contexts = []
        for s in row["sources"]:
            cid = int(s["chunk_id"])
            info = ctx_map.get(cid, {})
            contexts.append(info.get("content", ""))
        row["retrieved_contexts"] = contexts
        got_files = {str(s.get("file_title", "")) for s in row["sources"]}
        row["file_hit"] = bool(got_files & set(row["expected_files"]))
        row["category_hit"] = row["category"] in (row["knowledge_items"] or [])
        print(f"{row['id']} [{row['category']}] {row['user_input'][:18]} -> {len(row['response'])}字 "
              f"sources={len(row['sources'])} ctx={len(contexts)} hit={row['file_hit']} cat_hit={row['category_hit']}")

    ragas_out = OUT_DIR / "ragas_collected.jsonl"
    boundary_out = OUT_DIR / "ragas_boundary.jsonl"
    with ragas_out.open("w", encoding="utf-8") as f:
        for row in ragas_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with boundary_out.open("w", encoding="utf-8") as f:
        for row in boundary_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    missing = [r["id"] for r in ragas_rows if any(not c for c in r["retrieved_contexts"]) or r["error"]]
    print(f"完成：RAGAS 样本 {len(ragas_rows)} 条，边界用例 {len(boundary_rows)} 条，异常/缺上下文：{missing}")
    print(f"输出：{ragas_out} / {boundary_out}")


if __name__ == "__main__":
    main()
