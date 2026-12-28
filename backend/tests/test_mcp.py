"""MCP tests: real stdio protocol for discovery/failure; HTTP boundary mocked for provider success paths."""
import json

import httpx
import pytest

from app.config import get_settings
from app.mcp import client as mcp_client
from app.mcp.tools import extract, search
from app.mcp.tools.search import ToolError
from app.utils.url_safety import UnsafeURL, validate_public_url


_REAL_ASYNC_CLIENT = httpx.AsyncClient  # captured once so repeated mocking never stacks transports


def mock_httpx(monkeypatch, handler):
    real = _REAL_ASYNC_CLIENT

    class Mocked(real):
        def __init__(self, *a, **k):
            k["transport"] = httpx.MockTransport(handler)
            super().__init__(*a, **k)

    monkeypatch.setattr(httpx, "AsyncClient", Mocked)


@pytest.fixture
def keys(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "tavily_api_key", "tvly-test")
    monkeypatch.setattr(s, "firecrawl_api_key", "fc-test")


# ---- 15. MCP tool execution over the real protocol ---------------------------------------------
async def test_tool_discovery_over_mcp_protocol():
    tools = await mcp_client.list_tools()
    assert {t.name for t in tools} == {"web_search_tool", "extract_webpage_tool", "doc_research_tool"}
    schema = next(t for t in tools if t.name == "extract_webpage_tool").input_schema
    assert "url" in schema["properties"] and "url" in schema["required"]


@pytest.mark.parametrize(
    "tool,args,message",
    [
        ("web_search", {"query": "pgvector"}, "TAVILY_API_KEY is not configured"),
        ("doc_research", {"topic": "pgvector"}, "TAVILY_API_KEY is not configured"),
        ("extract_url", {"url": "https://93.184.216.34/"}, "FIRECRAWL_API_KEY is not configured"),
    ],
)
async def test_missing_credentials_fail_honestly_through_mcp(tool, args, message):
    with pytest.raises(mcp_client.MCPToolFailure, match=message):
        await mcp_client.call_tool(tool, args)


async def test_private_urls_are_refused_through_mcp():
    with pytest.raises(mcp_client.MCPToolFailure, match="URL rejected"):
        await mcp_client.call_tool("extract_url", {"url": "http://169.254.169.254/latest/meta-data"})


async def test_unknown_tool_name_is_rejected():
    with pytest.raises(mcp_client.MCPToolFailure, match="Unknown tool"):
        await mcp_client.call_tool("rm_rf", {})


# ---- tool behaviour with provider HTTP mocked ------------------------------------------------------
async def test_web_search_returns_structured_external_results(monkeypatch, keys):
    seen = {}

    def handler(request: httpx.Request):
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"results": [{"title": "T", "url": "https://x.org/a", "content": "snippet"}]})

    mock_httpx(monkeypatch, handler)
    out = await search.web_search("pgvector docs", 3)
    assert out["source_type"] == "external_research" and out["results"] == [
        {"title": "T", "url": "https://x.org/a", "snippet": "snippet"}
    ]
    assert seen["auth"] == "Bearer tvly-test" and seen["body"]["max_results"] == 3


async def test_doc_research_returns_titles_and_urls_only(monkeypatch, keys):
    mock_httpx(monkeypatch, lambda r: httpx.Response(200, json={"results": [{"title": "Docs", "url": "https://d.org", "content": "long body"}]}))
    out = await search.doc_research("pgvector", domains=["github.com"])
    assert out["references"] == [{"title": "Docs", "url": "https://d.org"}] and out["source_type"] == "external_research"


@pytest.mark.parametrize("status,message", [(401, "rejected the API key"), (429, "rate limit"), (500, "HTTP 500")])
async def test_provider_errors_are_surfaced(monkeypatch, keys, status, message):
    mock_httpx(monkeypatch, lambda r: httpx.Response(status, json={}))
    with pytest.raises(ToolError, match=message):
        await search.web_search("q")


async def test_provider_timeout_is_surfaced(monkeypatch, keys):
    def handler(request):
        raise httpx.ReadTimeout("slow")

    mock_httpx(monkeypatch, handler)
    with pytest.raises(ToolError, match="timed out"):
        await search.web_search("q")


async def test_extract_webpage_preserves_url_and_metadata(monkeypatch, keys):
    mock_httpx(
        monkeypatch,
        lambda r: httpx.Response(200, json={"success": True, "data": {"markdown": "# Hello\nBody", "metadata": {"title": "Hi", "statusCode": 200}}}),
    )
    out = await extract.extract_webpage("https://93.184.216.34/page")
    assert out["url"] == "https://93.184.216.34/page" and out["title"] == "Hi" and out["content"].startswith("# Hello")


async def test_extract_handles_inaccessible_and_empty_pages(monkeypatch, keys):
    mock_httpx(monkeypatch, lambda r: httpx.Response(404, json={}))
    with pytest.raises(ToolError, match="HTTP 404"):
        await extract.extract_webpage("https://93.184.216.34/missing")
    mock_httpx(monkeypatch, lambda r: httpx.Response(200, json={"success": True, "data": {"markdown": "  "}}))
    with pytest.raises(ToolError, match="no readable content"):
        await extract.extract_webpage("https://93.184.216.34/blank")


async def test_empty_queries_rejected(keys):
    with pytest.raises(ToolError):
        await search.web_search("   ")
    with pytest.raises(ToolError):
        await search.doc_research("")


# ---- URL safety --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/admin", "http://127.0.0.1:8000", "http://10.1.2.3/", "http://192.168.0.1/",
        "http://172.16.5.5/", "http://169.254.169.254/latest", "http://[::1]/", "http://0.0.0.0/",
        "ftp://example.com/file", "file:///etc/passwd", "http://user:pw@93.184.216.34/",
        "http://db.internal/", "http://host.docker.internal/", "", "javascript:alert(1)",
    ],
)
def test_unsafe_urls_are_blocked(url):
    with pytest.raises(UnsafeURL):
        validate_public_url(url, resolve=False)


def test_public_url_allowed():
    assert validate_public_url("https://93.184.216.34/docs", resolve=False) == "https://93.184.216.34/docs"


def test_hostname_resolving_to_private_address_is_blocked(monkeypatch):
    import socket

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("10.0.0.7", 443))])
    with pytest.raises(UnsafeURL, match="private"):
        validate_public_url("https://looks-public.example.com/")
