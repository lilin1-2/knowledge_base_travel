from dataclasses import dataclass
import os

from dotenv import load_dotenv

load_dotenv()


@dataclass
class McpConfig:
    """百炼联网搜索 MCP 配置。"""

    mcp_base_url: str
    api_key: str
    tool_name: str = "bailian_web_search"
    count: int = 3
    timeout: int = 10
    max_retry_attempts: int = 2


mcp_config = McpConfig(
    mcp_base_url=os.getenv("MCP_DASHSCOPE_BASE_URL") or "",
    api_key=os.getenv("OPENAI_API_KEY") or "",
)
