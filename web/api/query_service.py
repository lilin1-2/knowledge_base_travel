# 加载配置文件
import logging
from pathlib import Path

import dotenv
import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, RedirectResponse, StreamingResponse

from config.travel_kb_config import KB_ERROR_TEXT, LLM_ERROR_TEXT, LLMServiceError
from processor.query_processor.main_graph import KBQueryWorkflow
from utils.mongo_history_utils import clear_history, get_recent_messages
from utils.sse_utils import SSEEvent, create_sse_queue, push_to_session, sse_generator
from utils.task_utils import (
    TASK_STATUS_FAILED,
    TASK_STATUS_PROCESSING,
    get_task_result,
    set_task_result,
    update_task_status,
)

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="掌柜智库-旅游知识库检索api",
    description="旅游知识库检索系统的api接口服务",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _readable_error(e: Exception) -> str:
    if isinstance(e, LLMServiceError):
        return LLM_ERROR_TEXT
    text = str(e)
    if text in (KB_ERROR_TEXT, LLM_ERROR_TEXT):
        return text
    return KB_ERROR_TEXT


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def index():
    return RedirectResponse(url="/chat.html")


@app.get("/chat.html")
async def get_import_page():
    parent_path = Path(__file__).absolute().parent.parent
    html_path = parent_path / "page" / "chat.html"
    return FileResponse(html_path)


@app.get("/history/{session_id}")
def get_history(session_id: str):
    messages = get_recent_messages(session_id, limit=50)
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
def clear_chat_history(session_id: str):
    clear_history(session_id)
    return {"ok": True}


class QueryRequest(BaseModel):
    query: str
    session_id: str
    is_stream: bool


@app.post("/query")
async def query(queryRequest: QueryRequest, bg_task: BackgroundTasks):
    query_text = (queryRequest.query or "").strip()
    session_id = (queryRequest.session_id or "").strip()
    is_stream = queryRequest.is_stream

    if not query_text:
        raise HTTPException(status_code=400, detail="query 不能为空")
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id 不能为空")

    if is_stream:
        create_sse_queue(session_id)
    update_task_status(session_id, TASK_STATUS_PROCESSING, is_stream)

    if is_stream:
        bg_task.add_task(run_query_graph, session_id, query_text, is_stream)
        return {"message": "结果正在处理中...", "session_id": session_id}

    try:
        run_query_graph(session_id, query_text, is_stream)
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


def run_query_graph(session_id, query, is_stream):
    print("后台任务：启动检索工作流...")
    query_workflow = KBQueryWorkflow()
    init_state = {
        "session_id": session_id,
        "is_stream": is_stream,
        "original_query": query,
    }
    try:
        for _ in query_workflow.run(init_state, stream=is_stream):
            pass
    except Exception as e:
        print(f"检索工作流执行失败: {e}")
        logger.exception("检索工作流执行失败")
        error_msg = _readable_error(e)
        update_task_status(session_id, TASK_STATUS_FAILED)
        set_task_result(session_id, "error", error_msg)
        if is_stream:
            push_to_session(session_id, SSEEvent.ERROR, {"error": error_msg})
        else:
            raise RuntimeError(error_msg) from e


@app.get("/stream/{session_id}")
async def get_stream(session_id: str, request: Request):
    print("我来问问，答案生成了没有...")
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
