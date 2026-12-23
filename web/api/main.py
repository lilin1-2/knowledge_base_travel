import logging
from contextlib import asynccontextmanager
from pathlib import Path

import dotenv

dotenv.load_dotenv()

from fastapi import FastAPI, HTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, RedirectResponse

from utils.auth_utils import ensure_admin_user
from web.api.import_service import router as import_router
from web.api.query_service import router as query_router

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        ensure_admin_user()
    except Exception as exc:
        logger.exception("初始化管理员账号失败: %s", exc)
        raise
    yield


app = FastAPI(
    title="旅游知识库API",
    description="旅游知识库系统的统一 API 与页面服务（检索、问答、导入、历史、日志）",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^http://(127\.0\.0\.1|localhost)(:\d+)?$",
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


@app.get("/import.html")
async def get_import_page():
    return _serve_page("import.html")


@app.get("/admin/import")
async def get_admin_import_page():
    return RedirectResponse(url="/import.html")


app.include_router(import_router)
app.include_router(query_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
