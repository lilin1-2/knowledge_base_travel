import asyncio
import json

from agents.mcp import MCPServerStreamableHttp

from config.bailian_mcp_config import mcp_config
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.json_format_utils import serialize_json


class NodeWebSearchMcp(NodeBase):
    """
    节点功能：调用外部搜索引擎补充信息
    """

    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        print("联网搜索 is running ...")

        # 1 参数声明
        query = state.get("rewritten_query", "")
        docs = []

        # 2 调用 mcp 服务（异步函数调用）+ 3 解析结果
        # 网络搜索只是辅助信息，失败就降级为空列表，不能让整条问答挂掉
        try:
            result = asyncio.run(self._mcp_call(query))
            json_text = result.content[0].text
            pages = json.loads(json_text).get("pages") or []
        except Exception as e:
            logger.error(f"联网搜索失败，本次跳过网络结果: {e}")
            return {"web_search_docs": []}

        # 3 解析结果
        for page in pages:
            snippet = (page.get("snippet") or "").strip()
            # 空内容不占 RRF 名额
            if not snippet:
                continue
            docs.append(
                {
                    "url": (page.get("url") or "").strip(),
                    "title": (page.get("title") or "").strip(),
                    "snippet": snippet,
                }
            )

        # return state
        return {"web_search_docs": docs}

    # mcp工具
    async def _mcp_call(self, query):
        # mcp客户端
        search_mcp_tool = MCPServerStreamableHttp(
            name="search_mcp",
            cache_tools_list=True,
            max_retry_attempts=3,
            params={
                "url": mcp_config.mcp_base_url,
                "timeout": 10,
                "headers": {
                    "Authorization": f"Bearer {mcp_config.api_key}",
                },
            },
        )

        # 链接
        await search_mcp_tool.connect()
        try:
            # 搜索
            result = await search_mcp_tool.call_tool(
                tool_name="bailian_web_search",
                arguments={"query": query, "count": 3},
            )
            return result
        finally:
            # 不管成功失败都要断开，防止会话泄漏
            await search_mcp_tool.cleanup()


if __name__ == "__main__":
    init_state = {
        "rewritten_query": "B5 笔记本的电池要怎么保养？"
    }

    # 执行节点的业务调用
    node_web_search_mcp = NodeWebSearchMcp()
    result = node_web_search_mcp(init_state)
    logger.info(serialize_json(result, indent=4))
