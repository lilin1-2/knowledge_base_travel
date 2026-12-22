"""Langfuse 可观测性埋点（可选）。

配置了 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_BASE_URL 时：
- 每次问答生成一条 trace，并用 user_id / session_id / tags 关联；
- 查询日志记录 trace_id 与可跳转 Langfuse 的 trace_url。
未配置时所有函数安全降级为空操作，不影响问答。
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Callable, Optional

from dotenv import load_dotenv

load_dotenv()


def is_langfuse_configured() -> bool:
    return all(
        (os.getenv(key) or "").strip()
        for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")
    )


def _client():
    if not is_langfuse_configured():
        return None
    try:
        from langfuse import get_client

        return get_client()
    except Exception as exc:
        print(f"[langfuse] 初始化失败，已降级关闭埋点: {exc}")
        return None


def get_langfuse_base_url() -> str:
    return (os.getenv("LANGFUSE_BASE_URL") or "").strip().rstrip("/")


def trace_url_for(trace_id: str) -> str:
    if not trace_id:
        return get_langfuse_base_url()
    client = _client()
    if client is None:
        return get_langfuse_base_url()
    try:
        url = client.get_trace_url(trace_id=trace_id)
        return url or get_langfuse_base_url()
    except Exception:
        return get_langfuse_base_url()


def observed(name: str, as_type: str = "chain") -> Callable:
    """返回带 Langfuse 观测的装饰器；未配置时原样返回函数。"""

    def decorator(func: Callable) -> Callable:
        if not is_langfuse_configured():
            return func
        try:
            from langfuse import observe

            return observe(name=name, as_type=as_type)(func)
        except Exception as exc:
            print(f"[langfuse] observe 装饰器不可用，已跳过: {exc}")
            return func

    return decorator


@contextmanager
def trace_attributes(user_id: str = "", session_id: str = "", tags: Optional[list] = None):
    if not is_langfuse_configured():
        yield
        return
    try:
        from langfuse import propagate_attributes

        with propagate_attributes(
            user_id=user_id or None,
            session_id=session_id or None,
            tags=tags or ["travel-kb"],
            trace_name="travel-rag-query",
        ):
            yield
    except Exception:
        yield


def current_trace_id() -> str:
    client = _client()
    if client is None:
        return ""
    try:
        return client.get_current_trace_id() or ""
    except Exception:
        return ""


def update_current_span(
    output: Any = None,
    metadata: Any = None,
    status_message: str = "",
    level: str = "DEFAULT",
) -> None:
    client = _client()
    if client is None:
        return
    try:
        kwargs: dict = {"level": level}
        if output is not None:
            kwargs["output"] = output
        if metadata is not None:
            kwargs["metadata"] = metadata
        if status_message:
            kwargs["status_message"] = status_message
        client.update_current_span(**kwargs)
    except Exception as exc:
        print(f"[langfuse] 更新当前 span 失败（忽略）: {exc}")


def flush_langfuse() -> None:
    client = _client()
    if client is None:
        return
    try:
        client.flush()
    except Exception:
        pass
