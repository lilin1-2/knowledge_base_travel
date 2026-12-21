from pathlib import Path

from fastapi import FastAPI
from starlette.staticfiles import StaticFiles

base_path = Path(__file__).parent
print(base_path)
static_dir = base_path / "html"

webApp = FastAPI()

webApp.mount("/",StaticFiles(directory=static_dir),name="static")


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(webApp,host="127.0.0.1",port=8001)