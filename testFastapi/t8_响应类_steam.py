import asyncio

import uvicorn
from fastapi import FastAPI
from starlette.responses import StreamingResponse

webApp = FastAPI()

async def generate_stream():
    words = ["你","好","，","我","是","服务器","事件"]
    for word in words:
        await asyncio.sleep(1)
        yield word.encode("utf-8")

@webApp.get("/stream")
async def stream():
    print("stream...")
    return StreamingResponse(generate_stream(), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(webApp, host="127.0.0.1", port=8002)
