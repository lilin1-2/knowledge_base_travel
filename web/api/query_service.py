# 加载配置文件
from pathlib import Path

import dotenv
import uvicorn
from fastapi import FastAPI, BackgroundTasks,Request
from pydantic import BaseModel

from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, StreamingResponse, RedirectResponse

from processor.query_processor.main_graph import KBQueryWorkflow
from utils.mongo_history_utils import get_recent_messages, clear_history
from utils.sse_utils import create_sse_queue, sse_generator, push_to_session, SSEEvent
from utils.task_utils import (
    update_task_status,
    TASK_STATUS_PROCESSING,
    TASK_STATUS_FAILED,
    get_task_result,
)

dotenv.load_dotenv()

app = FastAPI(
    title="掌柜智库-检索api",
    description="检索系统的api接口服务"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def index():
    return RedirectResponse(url="/chat.html")


# 短链接提问题
@app.get("/chat.html")
async def get_import_page():
    parent_path = Path(__file__).absolute().parent.parent
    html_path = parent_path / "page" / "chat.html"
    return FileResponse(html_path)


# 查询历史对话
@app.get("/history/{session_id}")
def get_history(session_id: str):
    messages = get_recent_messages(session_id, limit=50)
    items = [
        {
            "role": m.get("role", ""),
            "text": m.get("text", ""),
            "ts": m.get("ts"),
            "image_urls": m.get("image_urls") or [],
        }
        for m in messages
    ]
    return {"items": items}


# 清空历史对话
@app.delete("/history/{session_id}")
def clear_chat_history(session_id: str):
    clear_history(session_id)
    return {"ok": True}


class QueryRequest(BaseModel):
    query: str
    session_id: str
    is_stream: bool


@app.post("/query")
async def query(queryRequest: QueryRequest,bg_task:BackgroundTasks):
    # 解析参数
    query = queryRequest.query
    session_id = queryRequest.session_id
    is_stream = queryRequest.is_stream

    # 调用工作流
    if is_stream:
        create_sse_queue(session_id)
    update_task_status(session_id, TASK_STATUS_PROCESSING, is_stream)

    if is_stream:
        # 后台任务启动工作流
        bg_task.add_task(run_query_graph,session_id,query,is_stream)
        return {"message": "结果正在处理中...",
                "session_id": session_id}
    else:
        # 几乎用不到
        try:
            state = run_query_graph(session_id, query, is_stream)
        except Exception as e:
            return {
                "message": "处理失败",
                "session_id": session_id,
                "answer": "",
                "error": str(e),
                "done_list": [],
            }
        answer = get_task_result(session_id, "answer", "")
        return {
            "message": "处理完成！",
            "session_id": session_id,
            "answer": answer,
            "done_list": []
        }

# 后台任务
def run_query_graph(session_id, query, is_stream):
    print("后台任务：启动检索工作流...")
    query_workflow = KBQueryWorkflow()
    init_state={
        "session_id": session_id,
        "is_stream": is_stream,
        "original_query": query,
    }
    try:
        for chunk in query_workflow.run(init_state,stream=is_stream):
            pass
    except Exception as e:
        # 节点异常时：更新任务状态；流式模式下发 error 事件，前端会显示错误并关闭连接
        print(f"检索工作流执行失败: {e}")
        update_task_status(session_id, TASK_STATUS_FAILED)
        if is_stream:
            push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})
        else:
            raise

# 长连接给答案
@app.get("/stream/{session_id}")
async def get_stream(session_id: str,request: Request):
    print("我来问问，答案生成了没有...")
    return StreamingResponse(
        sse_generator(session_id,request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
