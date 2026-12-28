"""MCP server exposing the three optional external tools over stdio.

Run directly:  python -m app.mcp.server
The backend's MCP client spawns this process and talks to it via the MCP protocol.
"""
import json

from mcp.server.fastmcp import FastMCP

from app.mcp.tools.extract import extract_webpage
from app.mcp.tools.search import ToolError, doc_research, web_search

mcp = FastMCP("knowledgehub-external")


def _ok(result: dict) -> str:
    return json.dumps({"ok": True, **result})


def _err(tool: str, exc: Exception) -> str:
    # Failures are reported as failures; nothing is substituted.
    return json.dumps({"ok": False, "tool": tool, "error": str(exc)})


@mcp.tool()
async def web_search_tool(query: str, max_results: int = 5) -> str:
    """Search the public web for external information (requires TAVILY_API_KEY).
    Results are EXTERNAL and are never company documents."""
    try:
        return _ok(await web_search(query, max_results))
    except ToolError as exc:
        return _err("web_search", exc)


@mcp.tool()
async def extract_webpage_tool(url: str) -> str:
    """Extract readable content from a public http(s) URL (requires FIRECRAWL_API_KEY).
    Private, loopback and internal addresses are refused."""
    try:
        return _ok(await extract_webpage(url))
    except ToolError as exc:
        return _err("extract_webpage", exc)


@mcp.tool()
async def doc_research_tool(topic: str, domains: list[str] | None = None, max_results: int = 5) -> str:
    """Find external official documentation and reference links for a topic (requires TAVILY_API_KEY).
    Returns titles and URLs only; results are EXTERNAL references."""
    try:
        return _ok(await doc_research(topic, domains, max_results))
    except ToolError as exc:
        return _err("doc_research", exc)


if __name__ == "__main__":
    mcp.run(transport="stdio")
