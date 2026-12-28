"""MCP client: spawns the MCP server over stdio and calls tools via the real protocol."""
import asyncio
import json
import os
import sys
from dataclasses import dataclass

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.config import get_settings

TOOL_NAMES = {
    "web_search": "web_search_tool",
    "extract_url": "extract_webpage_tool",
    "doc_research": "doc_research_tool",
}


class MCPToolFailure(Exception):
    """Raised when an external tool fails. The message is safe to show to the user."""


@dataclass
class ToolInfo:
    name: str
    description: str
    input_schema: dict


def _params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable, args=["-m", "app.mcp.server"], env={**os.environ}
    )


async def _with_session(fn, timeout: float):
    async def run():
        async with stdio_client(_params()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await fn(session)

    try:
        return await asyncio.wait_for(run(), timeout=timeout)
    except asyncio.TimeoutError as exc:
        raise MCPToolFailure("The external tool timed out.") from exc
    except MCPToolFailure:
        raise
    except Exception as exc:
        raise MCPToolFailure(f"The external tool service failed ({type(exc).__name__}).") from exc


async def list_tools() -> list[ToolInfo]:
    """Tool discovery over MCP."""

    async def fn(session: ClientSession):
        res = await session.list_tools()
        return [ToolInfo(t.name, t.description or "", t.inputSchema) for t in res.tools]

    return await _with_session(fn, 15)


async def call_tool(tool: str, arguments: dict) -> dict:
    """Call one external tool by its short name (web_search | extract_url | doc_research)."""
    if tool not in TOOL_NAMES:
        raise MCPToolFailure(f"Unknown tool '{tool}'.")
    timeout = get_settings().mcp_tool_timeout_seconds + 10

    async def fn(session: ClientSession):
        res = await session.call_tool(TOOL_NAMES[tool], arguments)
        # Return raw data only: exceptions raised inside the session are wrapped in an
        # ExceptionGroup by anyio and would lose the tool's own error message.
        return res.isError, "".join(getattr(b, "text", "") for b in res.content)

    is_error, text = await _with_session(fn, timeout)
    if is_error:
        raise MCPToolFailure("The external tool reported an error.")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MCPToolFailure("The external tool returned an unreadable response.") from exc
    if not payload.get("ok"):
        raise MCPToolFailure(payload.get("error") or "The external tool failed.")
    return payload


def call_tool_sync(tool: str, arguments: dict) -> dict:
    return asyncio.run(call_tool(tool, arguments))
