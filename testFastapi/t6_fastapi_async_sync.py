import threading
from fastapi import FastAPI

webApp = FastAPI()

@webApp.get("/simple-async")
async def simple_async():
    print(f"{threading.current_thread().ident}:simple_async...")
    return {"data":"hello 异步 web app ..."}

@webApp.get("/simple-sync")
async def simple_sync():
    print(f"{threading.current_thread().ident}:simple_sync...")
    return {"data":"hello 同步 web app ..."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(webApp, host="127.0.0.1", port=8002)