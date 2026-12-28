"""Firecrawl-backed readable-content extraction for a user-provided public URL."""
import asyncio

import httpx

from app.config import get_settings
from app.mcp.tools.search import EXTERNAL_LABEL, ToolError
from app.utils.url_safety import UnsafeURL, validate_public_url

FIRECRAWL_URL = "https://api.firecrawl.dev/v1/scrape"
MAX_CHARS = 20000


async def extract_webpage(url: str) -> dict:
    try:
        safe_url = await asyncio.to_thread(validate_public_url, url)
    except UnsafeURL as exc:
        raise ToolError(f"URL rejected: {exc}") from exc

    s = get_settings()
    if not s.firecrawl_api_key:
        raise ToolError("FIRECRAWL_API_KEY is not configured.")
    try:
        async with httpx.AsyncClient(timeout=s.mcp_tool_timeout_seconds) as client:
            resp = await client.post(
                FIRECRAWL_URL,
                json={"url": safe_url, "formats": ["markdown"], "onlyMainContent": True},
                headers={"Authorization": f"Bearer {s.firecrawl_api_key}"},
            )
    except httpx.TimeoutException as exc:
        raise ToolError("Extraction provider timed out.") from exc
    except httpx.HTTPError as exc:
        raise ToolError(f"Extraction provider unreachable ({type(exc).__name__}).") from exc
    if resp.status_code == 401:
        raise ToolError("Extraction provider rejected the API key.")
    if resp.status_code >= 400:
        raise ToolError(f"Page could not be extracted (HTTP {resp.status_code}).")

    body = resp.json()
    if not body.get("success", True):
        raise ToolError(f"Page could not be extracted: {str(body.get('error', 'unknown error'))[:200]}")
    data = body.get("data", {})
    content = (data.get("markdown") or "").strip()
    if not content:
        raise ToolError("The page returned no readable content.")
    meta = data.get("metadata", {}) or {}
    return {
        "source_type": EXTERNAL_LABEL,
        "tool": "extract_webpage",
        "url": safe_url,
        "title": meta.get("title"),
        "description": meta.get("description"),
        "status_code": meta.get("statusCode"),
        "content": content[:MAX_CHARS],
        "truncated": len(content) > MAX_CHARS,
    }
