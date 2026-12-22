import logging
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import dotenv
import uvicorn
from fastapi import BackgroundTasks, Depends, FastAPI, File, Request, Response, UploadFile
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, RedirectResponse

dotenv.load_dotenv()

from config.minio_config import minio_config
from config.travel_kb_config import KB_ERROR_TEXT
from processor.import_processor.exceptions import ImportProcessError
from processor.import_processor.main_graph import KBImportWorkflow
from utils.auth_utils import (
    add_audit_log,
    clear_auth_cookie,
    client_ip,
    ensure_admin_user,
    get_current_user,
    get_token_from_request,
    get_user_optional,
    require_admin,
    revoke_token,
)
from utils.minio_utils import get_minio_client
from utils.task_utils import (
    add_running_task,
    add_done_task,
    update_task_status,
    get_done_task_list,
    get_running_task_list,
    get_task_status,
    get_task_error,
    set_task_error,
    set_task_result,
    TASK_STATUS_PROCESSING,
    TASK_STATUS_COMPLETED,
    TASK_STATUS_FAILED,
)

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".md"}

app = FastAPI(
    title="旅游知识库-导入api",
    description="旅游知识库导入系统的api接口服务"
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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/import.html")
async def get_import_page():
    parent_path = Path(__file__).absolute().parent.parent
    html_path = parent_path / "page" / "import.html"
    return FileResponse(html_path)


@app.get("/")
def index():
    return RedirectResponse(url="/import.html")


@app.get("/auth/me")
def auth_me(current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"user": current_user}


@app.post("/auth/logout")
def auth_logout(response: Response, request: Request):
    token = get_token_from_request(request)
    user = get_user_optional(request)
    revoke_token(token)
    clear_auth_cookie(response)
    if user:
        add_audit_log(user, "logout", "退出登录", client_ip(request))
    return {"ok": True}


def _readable_import_error(exc: Exception) -> str:
    """把节点包装异常还原为可读的失败原因，避免把堆栈返回给前端。"""
    if isinstance(exc, ImportProcessError):
        cause = exc.cause
        if cause is not None:
            return _readable_import_error(cause)
        return str(exc) or KB_ERROR_TEXT
    text = str(exc).strip()
    return text or KB_ERROR_TEXT


@app.post("/upload", summary="上传旅游知识库文件", description="支持 PDF/Markdown，按“知识项-文档名”命名")
async def upload_file(
    bg_task: BackgroundTasks,
    request: Request,
    files: List[UploadFile] = File(...),
    current_user: Dict[str, Any] = Depends(require_admin),
):
    print("上传文件到服务器本地...")
    task_ids: List[str] = []
    failed_files: List[Dict[str, str]] = []
    data_based_root_dir = os.getenv("DATA_BASED_ROOT_DIR")  # 生成文件的服务器目录
    data_dir = os.path.join(data_based_root_dir, datetime.now().strftime("%Y%m%d"))
    print("存储文件的目录:", data_dir)
    os.makedirs(data_dir, exist_ok=True)

    for file in files:
        filename = (file.filename or "").strip()
        if not filename:
            failed_files.append({"filename": "", "error": "文件名为空"})
            continue

        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            failed_files.append({
                "filename": filename,
                "error": "仅支持 PDF/Markdown（.pdf/.md）",
            })
            continue

        task_id = str(uuid.uuid4())  # 随机字符串
        file_dir = os.path.join(data_dir, task_id)  # 将文件放在用任务id命名的目录下面
        os.makedirs(file_dir, exist_ok=True)
        import_file_path = os.path.join(file_dir, filename)

        try:
            with open(import_file_path, "wb") as f:
                shutil.copyfileobj(file.file, f)

            # 校验空文件：空文件不创建任务
            if os.path.getsize(import_file_path) == 0:
                shutil.rmtree(file_dir, ignore_errors=True)
                failed_files.append({"filename": filename, "error": "文件为空"})
                continue

            # minio将上传的文件在服务器上备份一份
            print("minio备份...")
            minio_client = get_minio_client()
            minio_bucket_name = minio_config.bucket_name
            minio_object_name = f"pdf_files/{datetime.now().strftime('%Y%m%d')}/{task_id}/{filename}"
            minio_client.fput_object(
                bucket_name=minio_bucket_name,
                object_name=minio_object_name,
                file_path=import_file_path,
                content_type=file.content_type or "application/octet-stream",
            )
        except Exception as e:
            logger.exception("文件保存/备份失败: %s", filename)
            shutil.rmtree(file_dir, ignore_errors=True)
            failed_files.append({"filename": filename, "error": f"文件保存失败：{_readable_import_error(e)}"})
            continue

        task_ids.append(task_id)

        # 添加上传日志
        add_running_task(task_id, "upload_file")
        set_task_result(task_id, "filename", filename)
        # 记日志
        add_done_task(task_id, "upload_file")

        # 调用工作流
        bg_task.add_task(run_graph_task, task_id, file_dir, import_file_path)

    uploaded_names = "、".join((f.filename or "") for f in files)
    add_audit_log(
        current_user,
        "import_upload",
        f"上传文件：{uploaded_names}；成功 {len(task_ids)} 个，校验失败 {len(failed_files)} 个",
        client_ip(request),
    )
    return {
        "code": 200,
        "message": "文件上传完成" if not failed_files else "文件上传完成（部分文件未通过校验）",
        "task_ids": task_ids,
        "failed_files": failed_files,
    }


# 导入工作流
def run_graph_task(task_id, file_dir, import_file_path):
    print("调用import工作流...")
    update_task_status(task_id, TASK_STATUS_PROCESSING)
    try:
        import_work_flow = KBImportWorkflow()
        init_state = {
            "import_file_path": import_file_path,
            "file_dir": file_dir,
            "task_id": task_id,
        }
        for event in import_work_flow.run(init_state, stream=True):
            for node_name, node_result in event.items():
                add_done_task(task_id, node_name)  # 前端输出xx节点已经完成
        update_task_status(task_id, TASK_STATUS_COMPLETED)
    except Exception as e:
        logger.exception("导入工作流执行失败 task_id=%s file=%s", task_id, import_file_path)
        set_task_error(task_id, _readable_import_error(e))
        update_task_status(task_id, TASK_STATUS_FAILED)


@app.get("/status/{task_id}")
async def get_status(
    task_id: str,
    current_user: Dict[str, Any] = Depends(require_admin),
):
    task_status_info: Dict[str, Any] = {
        "code": 200,
        "task_id": task_id,
        "done_list": get_done_task_list(task_id),
        "running_list": get_running_task_list(task_id),
        "status": get_task_status(task_id),
        "error": get_task_error(task_id),
    }
    return task_status_info


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
