import asyncio
from fastapi import FastAPI, BackgroundTasks
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

task_queues = {}

async def long_task(session_id: str):
    queue = asyncio.Queue()
    task_queues[session_id] = queue

    for i in range(5):
        msg = f"会话{session_id}处理结果{i + 1}"
        await queue.put(msg)
        await asyncio.sleep(1)

    await queue.put(None)

@app.get("/submit/{session_id}")#提交任务，让后端开始处理
async def submit_task(session_id: str, background_tasks: BackgroundTasks):
    background_tasks.add_task(long_task, session_id)#告诉 FastAPI：请在后台执行 long_task(session_id)
    #这里的后台任务并不意味着开启了一个独立线程或进程。FastAPI 的 BackgroundTasks 通常会在响应发送后执行任务。
    return {"message": "任务已启动", "session_id": session_id}

@app.get("/stream/{session_id}")#建立SSE连接，接收后端推送的结果
async def stream_result(session_id: str):
    async def event_generator():
        while session_id not in task_queues:
            await asyncio.sleep(0.1)
        queue = task_queues[session_id]

        while True:
            msg = await queue.get()
            if msg is None:
                break
#先把一个结果交出去，暂停在当前位置；等下一次继续执行时，再从暂停的位置接着运行
            yield f"data: {msg}\n\n"


    return StreamingResponse(event_generator(), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001)
































