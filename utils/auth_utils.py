"""
轻量用户体系、登录鉴权、查询日志/操作日志与历史消息查询工具。

- 用户/令牌/日志/历史都存放在现有 MongoDB（MONGO_DB_NAME，如 kb_travel）中；
- 密码使用标准库 PBKDF2-HMAC-SHA256 加盐哈希，不落明文；
- 登录令牌随机生成，数据库只存 SHA-256 摘要，7 天过期；
- 仅区分 user / admin 两种角色，不做部门与按钮权限树。
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import Depends, HTTPException, Request, Response
from pymongo import ASCENDING, DESCENDING
from pymongo.errors import DuplicateKeyError

from utils.mongo_history_utils import get_history_mongo_tool

COOKIE_NAME = "kb_token"
TOKEN_TTL_SECONDS = int(os.getenv("AUTH_TOKEN_DAYS", "7")) * 24 * 3600
USERNAME_RE = re.compile(r"^[\w\u4e00-\u9fa5-]{2,32}$")
_indexes_ready = False


def _db():
    global _indexes_ready
    db = get_history_mongo_tool().db
    if not _indexes_ready:
        db["users"].create_index([("username_lower", ASCENDING)], unique=True)
        db["auth_tokens"].create_index([("token_hash", ASCENDING)], unique=True)
        db["auth_tokens"].create_index([("expires_at", ASCENDING)], expireAfterSeconds=0)
        db["chat_message"].create_index([("user_id", ASCENDING), ("ts", DESCENDING)])
        db["chat_message"].create_index([("session_id", ASCENDING), ("ts", DESCENDING)])
        db["query_logs"].create_index([("created_at", DESCENDING)])
        db["query_logs"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
        db["audit_logs"].create_index([("created_at", DESCENDING)])
        db["audit_logs"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
        _indexes_ready = True
    return db


def fmt_ts(ts: Any) -> str:
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return ""


def _hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000).hex()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _public_user(user: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": str(user.get("_id", "")),
        "username": user.get("username", ""),
        "display_name": user.get("display_name") or user.get("username", ""),
        "role": user.get("role", "user"),
        "status": user.get("status", "active"),
        "created_at": user.get("created_at"),
        "created_time": fmt_ts(user.get("created_at")),
        "last_login_at": user.get("last_login_at"),
        "last_login_time": fmt_ts(user.get("last_login_at")) if user.get("last_login_at") else "",
    }


def ensure_admin_user() -> None:
    """启动时确保存在管理员账号（管理员账号不开放注册）。"""
    db = _db()
    username = os.getenv("ADMIN_USERNAME", "admin") or "admin"
    password = os.getenv("ADMIN_PASSWORD", "admin123456") or "admin123456"
    existing = db["users"].find_one({"username_lower": username.lower()})
    if existing:
        return
    if db["users"].count_documents({"role": "admin"}) == 0:
        salt = secrets.token_bytes(16)
        db["users"].insert_one(
            {
                "username": username,
                "username_lower": username.lower(),
                "display_name": "管理员",
                "password_hash": _hash_password(password, salt),
                "salt": salt.hex(),
                "role": "admin",
                "status": "active",
                "created_at": time.time(),
                "last_login_at": None,
            }
        )
        print(f"[auth] 已创建默认管理员账号：{username}（密码来自 ADMIN_PASSWORD 或默认值）")


def register_user(username: str, password: str, display_name: str = "") -> Tuple[Optional[Dict[str, Any]], str]:
    username = (username or "").strip()
    display_name = (display_name or "").strip()
    if not USERNAME_RE.match(username):
        return None, "用户名需为 2~32 位中文、字母、数字、下划线或连字符"
    if len(password or "") < 6 or len(password) > 64:
        return None, "密码长度需为 6~64 位"
    if len(display_name) > 32:
        return None, "显示名称不能超过 32 个字符"
    db = _db()
    salt = secrets.token_bytes(16)
    doc = {
        "username": username,
        "username_lower": username.lower(),
        "display_name": display_name or username,
        "password_hash": _hash_password(password, salt),
        "salt": salt.hex(),
        "role": "user",
        "status": "active",
        "created_at": time.time(),
        "last_login_at": None,
    }
    try:
        result = db["users"].insert_one(doc)
    except DuplicateKeyError:
        return None, "用户名已存在"
    doc["_id"] = result.inserted_id
    return _public_user(doc), ""


def authenticate_user(username: str, password: str) -> Tuple[Optional[Dict[str, Any]], str]:
    db = _db()
    user = db["users"].find_one({"username_lower": (username or "").strip().lower()})
    if not user:
        return None, "用户名或密码错误"
    if user.get("status") != "active":
        return None, "账号已被禁用，请联系管理员"
    salt = bytes.fromhex(user.get("salt", ""))
    if not hmac.compare_digest(_hash_password(password or "", salt), user.get("password_hash", "")):
        return None, "用户名或密码错误"
    db["users"].update_one({"_id": user["_id"]}, {"$set": {"last_login_at": time.time()}})
    user["last_login_at"] = time.time()
    return _public_user(user), ""


def issue_token(user: Dict[str, Any]) -> str:
    db = _db()
    token = secrets.token_urlsafe(32)
    now = time.time()
    db["auth_tokens"].insert_one(
        {
            "token_hash": _hash_token(token),
            "user_id": user["id"],
            "username": user["username"],
            "created_at": now,
            "expires_at": now + TOKEN_TTL_SECONDS,
        }
    )
    return token


def revoke_token(token: str) -> None:
    if token:
        _db()["auth_tokens"].delete_one({"token_hash": _hash_token(token)})


def _resolve_token(token: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """解析令牌：返回 (用户, 原因)，原因 "" 表示成功，invalid 表示无效/过期，disabled 表示账号被禁用。"""
    if not token:
        return None, "invalid"
    db = _db()
    record = db["auth_tokens"].find_one({"token_hash": _hash_token(token)})
    if not record:
        return None, "invalid"
    if float(record.get("expires_at", 0)) <= time.time():
        db["auth_tokens"].delete_one({"_id": record["_id"]})
        return None, "invalid"
    try:
        user = db["users"].find_one({"_id": ObjectId(record.get("user_id"))})
    except (InvalidId, TypeError):
        user = None
    if not user:
        return None, "invalid"
    if user.get("status") != "active":
        return None, "disabled"
    return _public_user(user), ""


def _user_from_token(token: str) -> Optional[Dict[str, Any]]:
    return _resolve_token(token)[0]


def get_token_from_request(request: Request) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.cookies.get(COOKIE_NAME, "")


def get_current_user(request: Request) -> Dict[str, Any]:
    user, reason = _resolve_token(get_token_from_request(request))
    if not user and reason == "disabled":
        raise HTTPException(status_code=403, detail="账号已被禁用，请联系管理员")
    if not user:
        raise HTTPException(status_code=401, detail="未登录或登录已过期")
    return user


def get_user_optional(request: Request) -> Optional[Dict[str, Any]]:
    return _user_from_token(get_token_from_request(request))


def require_admin(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="仅管理员可执行该操作")
    return current_user


def set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=TOKEN_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        path="/",
    )


def clear_auth_cookie(response: Response) -> None:
    response.delete_cookie(key=COOKIE_NAME, path="/")


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else ""


def add_audit_log(
    user: Optional[Dict[str, Any]],
    action: str,
    detail: str = "",
    ip: str = "",
    success: bool = True,
) -> None:
    try:
        _db()["audit_logs"].insert_one(
            {
                "user_id": (user or {}).get("id", ""),
                "username": (user or {}).get("username", ""),
                "action": action,
                "detail": (detail or "")[:500],
                "ip": ip,
                "success": bool(success),
                "created_at": time.time(),
            }
        )
    except Exception as exc:  # 日志失败不影响主流程
        print(f"[audit] 写入操作日志失败: {exc}")


def add_query_log(
    user: Dict[str, Any],
    session_id: str,
    query: str,
    answer: str,
    scope: str,
    knowledge_items: List[str],
    sources_count: int,
    is_stream: bool,
    status: str,
    duration_ms: int,
    error: str = "",
    trace_id: str = "",
) -> None:
    try:
        trace_url = ""
        if trace_id:
            try:
                from utils.langfuse_utils import trace_url_for

                trace_url = trace_url_for(trace_id)
            except Exception:
                trace_url = ""
        _db()["query_logs"].insert_one(
            {
                "user_id": user.get("id", ""),
                "username": user.get("username", ""),
                "session_id": session_id,
                "query": query[:1000],
                "answer_preview": (answer or "")[:300],
                "scope": scope,
                "knowledge_items": knowledge_items or [],
                "sources_count": int(sources_count or 0),
                "is_stream": bool(is_stream),
                "status": status,
                "error": (error or "")[:500],
                "duration_ms": int(duration_ms),
                "trace_id": trace_id or "",
                "trace_url": trace_url,
                "created_at": time.time(),
            }
        )
    except Exception as exc:
        print(f"[query_log] 写入查询日志失败: {exc}")


def _paginate(page: int, page_size: int) -> Tuple[int, int, int, int]:
    page = max(1, int(page or 1))
    page_size = min(100, max(1, int(page_size or 20)))
    return page, page_size, (page - 1) * page_size, page_size


def list_query_logs(
    current_user: Dict[str, Any],
    scope: str = "",
    username: str = "",
    status: str = "",
    keyword: str = "",
    page: int = 1,
    page_size: int = 20,
) -> Dict[str, Any]:
    db = _db()
    match: Dict[str, Any] = {}
    is_admin = current_user.get("role") == "admin"
    scope = (scope or "").strip().lower()
    if is_admin and not scope:
        scope = "all"
    if not (is_admin and scope == "all"):
        match["user_id"] = current_user["id"]
    elif (username or "").strip():
        match["username"] = {"$regex": re.escape(username.strip()), "$options": "i"}
    if (status or "").strip():
        match["status"] = status.strip()
    if (keyword or "").strip():
        pattern = re.escape(keyword.strip())
        match["$or"] = [
            {"query": {"$regex": pattern, "$options": "i"}},
            {"answer_preview": {"$regex": pattern, "$options": "i"}},
            {"error": {"$regex": pattern, "$options": "i"}},
        ]
    page, page_size, skip, limit = _paginate(page, page_size)
    total = db["query_logs"].count_documents(match)
    items = []
    for doc in db["query_logs"].find(match).sort("created_at", DESCENDING).skip(skip).limit(limit):
        items.append(
            {
                "id": str(doc.get("_id", "")),
                "user_id": doc.get("user_id", ""),
                "username": doc.get("username", ""),
                "session_id": doc.get("session_id", ""),
                "query": doc.get("query", ""),
                "answer_preview": doc.get("answer_preview", ""),
                "scope": doc.get("scope", ""),
                "knowledge_items": doc.get("knowledge_items") or [],
                "sources_count": doc.get("sources_count", 0),
                "is_stream": bool(doc.get("is_stream")),
                "status": doc.get("status", ""),
                "error": doc.get("error", ""),
                "duration_ms": doc.get("duration_ms", 0),
                "trace_id": doc.get("trace_id", ""),
                "trace_url": doc.get("trace_url", ""),
                "time": fmt_ts(doc.get("created_at")),
                "created_at": doc.get("created_at"),
            }
        )
    return {"items": items, "total": total, "page": page, "page_size": page_size}


def list_audit_logs(
    current_user: Dict[str, Any],
    scope: str = "",
    username: str = "",
    action: str = "",
    keyword: str = "",
    page: int = 1,
    page_size: int = 20,
) -> Dict[str, Any]:
    db = _db()
    match: Dict[str, Any] = {}
    is_admin = current_user.get("role") == "admin"
    scope = (scope or "").strip().lower()
    if is_admin and not scope:
        scope = "all"
    if not (is_admin and scope == "all"):
        match["user_id"] = current_user["id"]
    elif (username or "").strip():
        match["username"] = {"$regex": re.escape(username.strip()), "$options": "i"}
    if (action or "").strip():
        match["action"] = action.strip()
    if (keyword or "").strip():
        pattern = re.escape(keyword.strip())
        match["$or"] = [
            {"detail": {"$regex": pattern, "$options": "i"}},
            {"action": {"$regex": pattern, "$options": "i"}},
            {"username": {"$regex": pattern, "$options": "i"}},
        ]
    page, page_size, skip, limit = _paginate(page, page_size)
    total = db["audit_logs"].count_documents(match)
    items = []
    for doc in db["audit_logs"].find(match).sort("created_at", DESCENDING).skip(skip).limit(limit):
        items.append(
            {
                "id": str(doc.get("_id", "")),
                "user_id": doc.get("user_id", ""),
                "username": doc.get("username", ""),
                "action": doc.get("action", ""),
                "detail": doc.get("detail", ""),
                "ip": doc.get("ip", ""),
                "success": bool(doc.get("success", True)),
                "time": fmt_ts(doc.get("created_at")),
                "created_at": doc.get("created_at"),
            }
        )
    return {"items": items, "total": total, "page": page, "page_size": page_size}


def list_history_sessions(
    current_user: Dict[str, Any],
    scope: str = "own",
    username: str = "",
    keyword: str = "",
    page: int = 1,
    page_size: int = 20,
) -> Dict[str, Any]:
    db = _db()
    match: Dict[str, Any] = {}
    is_admin = current_user.get("role") == "admin"
    if not (is_admin and scope == "all"):
        match["user_id"] = current_user["id"]
    elif (username or "").strip():
        pattern = re.escape(username.strip())
        match["$or"] = [
            {"username": {"$regex": pattern, "$options": "i"}},
            {"user_id": {"$regex": pattern, "$options": "i"}},
        ]
    cursor = db["chat_message"].find(
        match,
        {"session_id": 1, "role": 1, "text": 1, "ts": 1, "user_id": 1, "username": 1},
    ).sort("ts", DESCENDING).limit(5000)
    groups: Dict[str, Dict[str, Any]] = {}
    for msg in cursor:
        sid = msg.get("session_id") or ""
        if not sid:
            continue
        group = groups.get(sid)
        if group is None:
            group = {
                "session_id": sid,
                "user_id": msg.get("user_id") or "",
                "username": msg.get("username") or "",
                "message_count": 0,
                "last_ts": msg.get("ts") or 0,
                "first_ts": msg.get("ts") or 0,
                "last_text": "",
                "last_role": "",
                "last_question": "",
                "texts": [],
            }
            groups[sid] = group
        text = msg.get("text") or ""
        group["message_count"] += 1
        group["first_ts"] = min(group["first_ts"], msg.get("ts") or 0)
        group["texts"].append(text)
        if not group["last_text"]:
            group["last_text"] = text[:120]
            group["last_role"] = msg.get("role") or ""
        if not group["last_question"] and msg.get("role") == "user":
            group["last_question"] = text[:200]
    kw = (keyword or "").strip().lower()
    sessions = []
    for group in groups.values():
        if kw and not any(kw in (t or "").lower() for t in group["texts"]):
            continue
        sessions.append(
            {
                "session_id": group["session_id"],
                "user_id": group["user_id"],
                "username": group["username"],
                "message_count": group["message_count"],
                "last_ts": group["last_ts"],
                "first_ts": group["first_ts"],
                "last_time": fmt_ts(group["last_ts"]),
                "first_time": fmt_ts(group["first_ts"]),
                "last_text": group["last_text"],
                "last_role": group["last_role"],
                "last_question": group["last_question"],
            }
        )
    sessions.sort(key=lambda x: x.get("last_ts") or 0, reverse=True)
    page, page_size, skip, limit = _paginate(page, page_size)
    total = len(sessions)
    return {"items": sessions[skip: skip + limit], "total": total, "page": page, "page_size": page_size}


def get_session_owner(session_id: str) -> Optional[str]:
    doc = _db()["chat_message"].find_one(
        {"session_id": session_id}, {"user_id": 1}, sort=[("ts", ASCENDING)]
    )
    if not doc:
        return None
    return doc.get("user_id") or ""


def can_access_session(session_id: str, current_user: Dict[str, Any]) -> bool:
    if current_user.get("role") == "admin":
        return True
    doc = _db()["chat_message"].find_one({"session_id": session_id}, {"user_id": 1})
    if not doc:
        return True
    return doc.get("user_id") == current_user["id"]


def list_users(keyword: str = "", status: str = "", page: int = 1, page_size: int = 20) -> Dict[str, Any]:
    db = _db()
    match: Dict[str, Any] = {}
    if (keyword or "").strip():
        pattern = re.escape(keyword.strip())
        match["$or"] = [
            {"username": {"$regex": pattern, "$options": "i"}},
            {"display_name": {"$regex": pattern, "$options": "i"}},
        ]
    if (status or "").strip():
        match["status"] = status.strip()
    page, page_size, skip, limit = _paginate(page, page_size)
    total = db["users"].count_documents(match)
    items = []
    for doc in db["users"].find(match, {"password_hash": 0, "salt": 0}).sort("created_at", DESCENDING).skip(skip).limit(limit):
        items.append(_public_user(doc))
    return {"items": items, "total": total, "page": page, "page_size": page_size}


def set_user_status(target_id: str, status: str) -> Tuple[Optional[Dict[str, Any]], str]:
    if status not in ("active", "disabled"):
        return None, "状态只能是 active 或 disabled"
    db = _db()
    try:
        oid = ObjectId(target_id)
    except (InvalidId, TypeError):
        return None, "用户不存在"
    user = db["users"].find_one({"_id": oid})
    if not user:
        return None, "用户不存在"
    db["users"].update_one({"_id": oid}, {"$set": {"status": status}})
    user["status"] = status
    return _public_user(user), ""


def get_admin_overview() -> Dict[str, Any]:
    db = _db()
    now = datetime.now()
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    chats = db["chat_message"]
    langfuse_base = ""
    langfuse_configured = False
    try:
        from utils.langfuse_utils import get_langfuse_base_url, is_langfuse_configured

        langfuse_base = get_langfuse_base_url()
        langfuse_configured = is_langfuse_configured()
    except Exception:
        pass
    return {
        "total_users": db["users"].count_documents({}),
        "active_users": db["users"].count_documents({"status": "active"}),
        "total_queries": db["query_logs"].count_documents({}),
        "today_queries": db["query_logs"].count_documents({"created_at": {"$gte": day_start}}),
        "failed_queries": db["query_logs"].count_documents({"status": "failed"}),
        "total_sessions": len(chats.distinct("session_id")),
        "langfuse_url": langfuse_base,
        "langfuse_configured": langfuse_configured,
    }
