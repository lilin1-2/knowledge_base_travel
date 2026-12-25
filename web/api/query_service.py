# 加载配置文件
import logging
import time
from pathlib import Path
from typing import Any, Dict

import dotenv
import uvicorn
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, RedirectResponse, StreamingResponse

dotenv.load_dotenv()

from config.travel_kb_config import (  # noqa: E402
    AMBIGUOUS_CLARIFY_MARKER,
    CLARIFY_TEXT,
    KB_ERROR_TEXT,
    LLM_ERROR_TEXT,
    LLMServiceError,
    NOT_FOUND_TEXT,
    OUT_OF_SCOPE_TEXT,
    REALTIME_NOT_SUPPORTED_TEXT,
    REFUND_CLARIFY_TEXT,
)
from processor.query_processor.main_graph import KBQueryWorkflow  # noqa: E402
from utils.auth_utils import (  # noqa: E402
    add_audit_log,
    add_query_log,
    authenticate_user,
    can_access_session,
    clear_auth_cookie,
    client_ip,
    ensure_admin_user,
    fmt_ts,
    get_admin_overview,
    get_current_user,
    get_session_owner,
    get_token_from_request,
    get_user_optional,
    issue_token,
    list_audit_logs,
    list_history_sessions,
    list_query_logs,
    list_users,
    register_user,
    require_admin,
    revoke_token,
    set_auth_cookie,
    set_user_status,
)
from utils.langfuse_utils import (  # noqa: E402
    current_trace_id,
    flush_langfuse,
    observed,
    trace_attributes,
    update_current_span,
)
from utils.mongo_history_utils import (  # noqa: E402
    clear_history,
    get_history_mongo_tool,
    get_recent_messages,
)
from utils.sse_utils import SSEEvent, create_sse_queue, push_to_session, sse_generator  # noqa: E402
from utils.task_utils import (  # noqa: E402
    TASK_STATUS_FAILED,
    TASK_STATUS_PROCESSING,
    get_task_result,
    set_task_result,
    update_task_status,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PERF_DIR = PROJECT_ROOT / "docs" / "perf"

app = FastAPI(
    title="旅游知识库检索API",
    description="旅游知识库检索系统的api接口服务",
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^http://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup():
    try:
        ensure_admin_user()
    except Exception as exc:
        logger.exception("初始化管理员账号失败: %s", exc)
        raise


def _readable_error(e: Exception) -> str:
    if isinstance(e, LLMServiceError):
        return LLM_ERROR_TEXT
    text = str(e)
    if text in (KB_ERROR_TEXT, LLM_ERROR_TEXT):
        return text
    return KB_ERROR_TEXT


def _classify_scope(answer: str, sources: list, knowledge_items: list) -> str:
    answer = (answer or "").strip()
    if answer == OUT_OF_SCOPE_TEXT or answer == REALTIME_NOT_SUPPORTED_TEXT:
        return "out_of_scope"
    if answer == CLARIFY_TEXT or answer == REFUND_CLARIFY_TEXT:
        return "clarify"
    if answer.startswith(AMBIGUOUS_CLARIFY_MARKER):
        return "clarify"
    if answer == NOT_FOUND_TEXT:
        return "not_found"
    if answer == KB_ERROR_TEXT:
        return "kb_error"
    if answer == LLM_ERROR_TEXT:
        return "llm_error"
    if sources:
        return "travel"
    return "unknown"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def index():
    return RedirectResponse(url="/chat.html")


def _serve_page(filename: str):
    html_path = PROJECT_ROOT / "web" / "page" / filename
    if not html_path.is_file():
        raise HTTPException(status_code=404, detail="页面不存在")
    return FileResponse(html_path)


@app.get("/chat.html")
async def get_chat_page():
    return _serve_page("chat.html")


@app.get("/login.html")
async def get_login_page():
    return _serve_page("login.html")


@app.get("/history.html")
async def get_history_page():
    return _serve_page("history.html")


@app.get("/logs.html")
async def get_logs_page():
    return _serve_page("logs.html")


class AuthRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(AuthRequest):
    display_name: str = ""


class UserStatusRequest(BaseModel):
    status: str


@app.post("/auth/register")
def auth_register(req: RegisterRequest, response: Response, request: Request):
    user, err = register_user(req.username, req.password, req.display_name)
    if err:
        raise HTTPException(status_code=400, detail=err)
    token = issue_token(user)
    set_auth_cookie(response, token)
    add_audit_log(user, "register", f"注册账号：{user['username']}", client_ip(request))
    return {"user": user, "message": "注册成功"}


@app.post("/auth/login")
def auth_login(req: AuthRequest, response: Response, request: Request):
    user, err = authenticate_user(req.username, req.password)
    if err:
        disabled = err == "账号已被禁用，请联系管理员"
        add_audit_log(
            {"id": "", "username": (req.username or "").strip()},
            "login_failed",
            "disabled" if disabled else "bad_credentials",
            client_ip(request),
            success=False,
        )
        raise HTTPException(status_code=403 if disabled else 401, detail=err)
    token = issue_token(user)
    set_auth_cookie(response, token)
    add_audit_log(user, "login", "登录成功", client_ip(request))
    return {"user": user, "message": "登录成功"}


@app.post("/auth/logout")
def auth_logout(response: Response, request: Request):
    token = get_token_from_request(request)
    user = get_user_optional(request)
    revoke_token(token)
    clear_auth_cookie(response)
    if user:
        add_audit_log(user, "logout", "退出登录", client_ip(request))
    return {"ok": True}


@app.get("/auth/me")
def auth_me(current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"user": current_user}


@app.get("/history/{session_id}")
def get_history(session_id: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    if not can_access_session(session_id, current_user):
        raise HTTPException(status_code=403, detail="无权查看该会话历史")
    messages = get_recent_messages(session_id, limit=200)
    items = [
        {
            "role": m.get("role", ""),
            "text": m.get("text", ""),
            "ts": m.get("ts"),
            "image_urls": m.get("image_urls") or [],
            "sources": m.get("sources") or [],
            "knowledge_items": m.get("item_names") or [],
        }
        for m in messages
    ]
    return {"items": items}


@app.delete("/history/{session_id}")
def clear_chat_history(
    session_id: str,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    if not can_access_session(session_id, current_user):
        raise HTTPException(status_code=403, detail="无权清空该会话历史")
    deleted = clear_history(session_id)
    add_audit_log(
        current_user,
        "clear_history",
        f"清空会话历史 session_id={session_id}，删除 {deleted} 条",
        client_ip(request),
    )
    return {"ok": True}


@app.get("/api/history/sessions")
def api_history_sessions(
    scope: str = "own",
    username: str = "",
    keyword: str = "",
    page: int = 1,
    page_size: int = 20,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return list_history_sessions(current_user, scope, username, keyword, page, page_size)


@app.get("/api/history/sessions/{session_id}")
def api_history_session_detail(
    session_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    if not can_access_session(session_id, current_user):
        raise HTTPException(status_code=403, detail="无权查看该会话历史")
    tool = get_history_mongo_tool()
    total = tool.chat_message.count_documents({"session_id": session_id})
    if total == 0:
        raise HTTPException(status_code=404, detail="会话不存在")
    first_doc = tool.chat_message.find_one(
        {"session_id": session_id}, sort=[("ts", 1)]
    )
    last_doc = tool.chat_message.find_one(
        {"session_id": session_id}, sort=[("ts", -1)]
    )
    messages = get_recent_messages(session_id, limit=500)
    items = [
        {
            "role": m.get("role", ""),
            "text": m.get("text", ""),
            "ts": m.get("ts"),
            "image_urls": m.get("image_urls") or [],
            "sources": m.get("sources") or [],
            "knowledge_items": m.get("item_names") or [],
        }
        for m in messages
    ]
    meta_source = first_doc or last_doc or {}
    return {
        "session": {
            "session_id": session_id,
            "user_id": meta_source.get("user_id") or "",
            "username": meta_source.get("username") or "",
            "message_count": total,
            "last_time": fmt_ts((last_doc or {}).get("ts")),
        },
        "items": items,
    }


@app.get("/api/logs/queries")
def api_query_logs(
    scope: str = "",
    username: str = "",
    status: str = "",
    keyword: str = "",
    page: int = 1,
    page_size: int = 20,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return list_query_logs(current_user, scope, username, status, keyword, page, page_size)


@app.get("/api/logs/audit")
def api_audit_logs(
    scope: str = "",
    username: str = "",
    action: str = "",
    keyword: str = "",
    page: int = 1,
    page_size: int = 20,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return list_audit_logs(current_user, scope, username, action, keyword, page, page_size)


@app.get("/api/admin/overview")
def api_admin_overview(
    current_user: Dict[str, Any] = Depends(require_admin),
):
    overview = get_admin_overview()
    overview["locust_report_url"] = (
        "/perf/locust-report.html" if (PERF_DIR / "locust-report.html").is_file() else ""
    )
    return overview


@app.get("/api/admin/users")
def api_admin_users(
    keyword: str = "",
    status: str = "",
    page: int = 1,
    page_size: int = 20,
    current_user: Dict[str, Any] = Depends(require_admin),
):
    return list_users(keyword, status, page, page_size)


@app.patch("/api/admin/users/{user_id}/status")
def api_admin_set_user_status(
    user_id: str,
    req: UserStatusRequest,
    request: Request,
    current_user: Dict[str, Any] = Depends(require_admin),
):
    if user_id == current_user["id"] and req.status == "disabled":
        raise HTTPException(status_code=400, detail="不能禁用当前登录的管理员账号")
    user, err = set_user_status(user_id, req.status)
    if err:
        raise HTTPException(status_code=400, detail=err)
    action_text = "启用账号" if req.status == "active" else "禁用账号"
    add_audit_log(
        current_user,
        "toggle_user",
        f"{action_text}：{user['username']}（{user['id']}）",
        client_ip(request),
    )
    return {"user": user}


@app.get("/perf/{filename:path}")
def get_perf_report(
    filename: str,
    current_user: Dict[str, Any] = Depends(require_admin),
):
    base = PERF_DIR.resolve()
    target = (base / filename).resolve()
    if base != target and base not in target.parents:
        raise HTTPException(status_code=404, detail="文件不存在")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="压测报告尚未生成")
    return FileResponse(target)


class QueryRequest(BaseModel):
    query: str
    session_id: str
    is_stream: bool
    enable_web_search: bool = False


def _ensure_session_access(session_id: str, current_user: Dict[str, Any]) -> None:
    # 对话接入（/query、/stream）只允许会话所属用户本人；管理员查询历史仍走 can_access_session。
    owner = get_session_owner(session_id)
    if owner and owner != current_user["id"]:
        raise HTTPException(status_code=403, detail="无权访问该会话")
    task_owner = str(get_task_result(session_id, "user_id", "") or "")
    if task_owner and task_owner != current_user["id"]:
        raise HTTPException(status_code=403, detail="无权访问该会话")


@app.post("/query")
async def query(
    queryRequest: QueryRequest,
    bg_task: BackgroundTasks,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    query_text = (queryRequest.query or "").strip()
    session_id = (queryRequest.session_id or "").strip()
    is_stream = queryRequest.is_stream
    enable_web_search = bool(queryRequest.enable_web_search)

    if not query_text:
        raise HTTPException(status_code=400, detail="query 不能为空")
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id 不能为空")
    _ensure_session_access(session_id, current_user)

    if is_stream:
        create_sse_queue(session_id)
    set_task_result(session_id, "user_id", current_user["id"])
    update_task_status(session_id, TASK_STATUS_PROCESSING, is_stream)

    if is_stream:
        bg_task.add_task(
            run_query_graph,
            session_id,
            query_text,
            is_stream,
            current_user["id"],
            current_user["username"],
            enable_web_search,
        )
        return {"message": "结果正在处理中...", "session_id": session_id}

    try:
        run_query_graph(
            session_id,
            query_text,
            is_stream,
            current_user["id"],
            current_user["username"],
            enable_web_search,
        )
    except Exception as e:
        logger.exception("非流式问答执行失败: %s", e)
        error_msg = _readable_error(e)
        return {
            "message": "处理失败",
            "session_id": session_id,
            "answer": "",
            "sources": [],
            "knowledge_items": [],
            "image_urls": [],
            "error": error_msg,
            "done_list": [],
        }

    return {
        "message": "处理完成！",
        "session_id": session_id,
        "answer": get_task_result(session_id, "answer", ""),
        "sources": get_task_result(session_id, "sources", []),
        "knowledge_items": get_task_result(session_id, "knowledge_items", []),
        "image_urls": get_task_result(session_id, "image_urls", []),
        "error": get_task_result(session_id, "error", ""),
        "done_list": [],
    }


def _run_query_graph_impl(
    session_id, query, is_stream, user_id="", username="", enable_web_search=False
):
    print("后台任务：启动检索工作流...")
    started_at = time.time()
    trace_id = ""
    user = {"id": user_id, "username": username}
    try:
        with trace_attributes(user_id=user_id, session_id=session_id, tags=["travel-kb"]):
            query_workflow = KBQueryWorkflow()
            init_state = {
                "session_id": session_id,
                "is_stream": is_stream,
                "original_query": query,
                "user_id": user_id,
                "username": username,
                "enable_web_search": bool(enable_web_search),
            }
            for _ in query_workflow.run(init_state, stream=is_stream):
                pass
            trace_id = current_trace_id()
            answer = get_task_result(session_id, "answer", "")
            sources = get_task_result(session_id, "sources", [])
            knowledge_items = get_task_result(session_id, "knowledge_items", [])
            scope = _classify_scope(answer, sources, knowledge_items)
            set_task_result(session_id, "scope", scope)
            duration_ms = int((time.time() - started_at) * 1000)
            update_current_span(
                output={
                    "answer": str(answer)[:500],
                    "scope": scope,
                    "knowledge_items": knowledge_items,
                    "sources_count": len(sources or []),
                },
                metadata={
                    "session_id": session_id,
                    "user_id": user_id,
                    "duration_ms": duration_ms,
                    "is_stream": is_stream,
                    "enable_web_search": bool(enable_web_search),
                },
            )
            add_query_log(
                user,
                session_id,
                query,
                answer,
                scope,
                knowledge_items,
                len(sources or []),
                is_stream,
                "success",
                duration_ms,
                "",
                trace_id,
            )
    except Exception as e:
        print(f"检索工作流执行失败: {e}")
        logger.exception("检索工作流执行失败")
        error_msg = _readable_error(e)
        trace_id = trace_id or current_trace_id()
        duration_ms = int((time.time() - started_at) * 1000)
        update_current_span(
            output={"error": error_msg},
            metadata={
                "session_id": session_id,
                "user_id": user_id,
                "duration_ms": duration_ms,
                "is_stream": is_stream,
                "enable_web_search": bool(enable_web_search),
            },
            status_message=error_msg,
            level="ERROR",
        )
        add_query_log(
            user,
            session_id,
            query,
            get_task_result(session_id, "answer", ""),
            "llm_error" if error_msg == LLM_ERROR_TEXT else "kb_error",
            [],
            0,
            is_stream,
            "failed",
            duration_ms,
            error_msg,
            trace_id,
        )
        update_task_status(session_id, TASK_STATUS_FAILED)
        set_task_result(session_id, "error", error_msg)
        if is_stream:
            push_to_session(session_id, SSEEvent.ERROR, {"error": error_msg})
        else:
            raise RuntimeError(error_msg) from e


_traced_run_query_graph = observed(name="travel-rag-query", as_type="chain")(_run_query_graph_impl)


def run_query_graph(
    session_id, query, is_stream, user_id="", username="", enable_web_search=False
):
    try:
        return _traced_run_query_graph(
            session_id, query, is_stream, user_id, username, bool(enable_web_search)
        )
    finally:
        flush_langfuse()


@app.get("/stream/{session_id}")
async def get_stream(
    session_id: str,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    print("我来问问，答案生成了没有...")
    _ensure_session_access(session_id, current_user)
    return StreamingResponse(
        sse_generator(session_id, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
