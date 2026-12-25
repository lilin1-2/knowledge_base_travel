"""联网搜索节点（d 节点）：由请求中的 enable_web_search 开关控制，默认不执行。"""

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor

from agents.mcp import MCPServerStreamableHttp

from config.bailian_mcp_config import mcp_config
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState

logger = logging.getLogger(__name__)


class NodeWebSearchMcp(NodeBase):
    """调用百炼联网搜索 MCP，返回 {url, title, snippet} 列表。"""

    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        print("联网搜索 is running ...")

        # 双重保护：图路由已确保关闭时不进入本节点，直接单测/复用节点时也不联网
        if not state.get("enable_web_search"):
            return {"web_search_docs": []}

        query = str(state.get("rewritten_query") or state.get("original_query") or "").strip()
        if not query:
            return {"web_search_docs": []}
        if not mcp_config.mcp_base_url or not mcp_config.api_key:
            logger.warning("联网搜索未配置 MCP_DASHSCOPE_BASE_URL / OPENAI_API_KEY，跳过本次网络结果")
            return {"web_search_docs": []}

        # 网络搜索只是辅助信息，失败时降级为空列表，不影响本地问答
        try:
            result = self._run_coro_sync(self._mcp_call(query))
            docs = self._parse_result(result)
        except Exception as e:
            logger.warning("联网搜索失败，本次跳过网络结果: %s", e)
            return {"web_search_docs": []}

        print(f"联网搜索命中 {len(docs)} 条")
        return {"web_search_docs": docs}

    @staticmethod
    def _parse_result(result):
        contents = getattr(result, "content", None) or []
        if not contents:
            return []
        json_text = getattr(contents[0], "text", "") or ""
        if not json_text:
            return []
        payload = json.loads(json_text)
        pages = payload.get("pages") if isinstance(payload, dict) else payload
        if not isinstance(pages, list):
            return []

        docs = []
        seen = set()
        max_count = max(1, int(mcp_config.count))
        for page in pages:
            if not isinstance(page, dict):
                continue
            snippet = str(page.get("snippet") or page.get("content") or "").strip()
            if not snippet:
                continue
            url = str(page.get("url") or "").strip()
            title = str(page.get("title") or url).strip()
            key = url or title
            if not key or key in seen:
                continue
            seen.add(key)
            docs.append({"url": url, "title": title, "snippet": snippet})
            if len(docs) >= max_count:
                break
        return docs

    @staticmethod
    def _run_coro_sync(coro):
        """兼容同步节点在事件循环线程内被调用的情况（如非流式 async 接口）。"""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    async def _mcp_call(self, query):
        search_mcp_tool = MCPServerStreamableHttp(
            name="search_mcp",
            cache_tools_list=True,
            max_retry_attempts=mcp_config.max_retry_attempts,
            params={
                "url": mcp_config.mcp_base_url,
                "timeout": mcp_config.timeout,
                "headers": {"Authorization": f"Bearer {mcp_config.api_key}"},
            },
        )
        try:
            await asyncio.wait_for(search_mcp_tool.connect(), timeout=mcp_config.timeout)
            return await asyncio.wait_for(
                search_mcp_tool.call_tool(
                    tool_name=mcp_config.tool_name,
                    arguments={"query": query, "count": mcp_config.count},
                ),
                timeout=mcp_config.timeout,
            )
        finally:
            try:
                await asyncio.wait_for(search_mcp_tool.cleanup(), timeout=5)
            except Exception:
                pass
