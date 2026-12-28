"""Tavily-backed tools: general web search and external documentation research."""
import httpx

from app.config import get_settings

TAVILY_URL = "https://api.tavily.com/search"
EXTERNAL_LABEL = "external_research"


class ToolError(Exception):
    pass


async def _tavily(payload: dict) -> dict:
    s = get_settings()
    if not s.tavily_api_key:
        raise ToolError("TAVILY_API_KEY is not configured.")
    try:
        async with httpx.AsyncClient(timeout=s.mcp_tool_timeout_seconds) as client:
            resp = await client.post(
                TAVILY_URL, json=payload, headers={"Authorization": f"Bearer {s.tavily_api_key}"}
            )
    except httpx.TimeoutException as exc:
        raise ToolError("Search provider timed out.") from exc
    except httpx.HTTPError as exc:
        raise ToolError(f"Search provider unreachable ({type(exc).__name__}).") from exc
    if resp.status_code == 401:
        raise ToolError("Search provider rejected the API key.")
    if resp.status_code == 429:
        raise ToolError("Search provider rate limit reached.")
    if resp.status_code >= 400:
        raise ToolError(f"Search provider error (HTTP {resp.status_code}).")
    return resp.json()


async def web_search(query: str, max_results: int = 5) -> dict:
    """Search the public web. Returns titles, URLs and short snippets."""
    query = query.strip()
    if not query:
        raise ToolError("Query must not be empty.")
    data = await _tavily(
        {"query": query[:400], "max_results": max(1, min(max_results, 10)), "include_answer": False}
    )
    return {
        "source_type": EXTERNAL_LABEL,
        "tool": "web_search",
        "query": query,
        "results": [
            {"title": r.get("title"), "url": r.get("url"), "snippet": (r.get("content") or "")[:600]}
            for r in data.get("results", [])
        ],
    }


async def doc_research(topic: str, domains: list[str] | None = None, max_results: int = 5) -> dict:
    """Find official documentation and reference material. Returns titles and URLs only."""
    topic = topic.strip()
    if not topic:
        raise ToolError("Topic must not be empty.")
    payload = {
        "query": f"{topic[:300]} official documentation reference",
        "max_results": max(1, min(max_results, 10)),
        "search_depth": "advanced",
        "include_answer": False,
    }
    if domains:
        payload["include_domains"] = [d.strip().lower() for d in domains if d.strip()][:10]
    data = await _tavily(payload)
    return {
        "source_type": EXTERNAL_LABEL,
        "tool": "doc_research",
        "topic": topic,
        "references": [{"title": r.get("title"), "url": r.get("url")} for r in data.get("results", [])],
    }
