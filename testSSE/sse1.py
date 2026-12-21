import asyncio

import uvicorn
from fastapi import FastAPI
from httpcore import Request
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

async def event_generator():
    print("事件生成...模拟模型在服务器上的生成过程...")
    for i in range(10):
        if i==9:
            yield f"data:[END]\n\n"
        yield f"data:这是第{i}个事件...\n\n"
        await asyncio.sleep(1)

@app.get("/simple_stream")
async def simple_stream():
    print("事件接口...")
    return StreamingResponse(
        event_generator(), media_type="text/event-stream")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8002)
