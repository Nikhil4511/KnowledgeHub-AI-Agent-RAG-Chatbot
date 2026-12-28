import pytest
from sqlalchemy import select

from app.agents.state import RagDeps
from app.database import SessionLocal
from app.mcp.client import MCPToolFailure
from app.models import Document, Message, MessageSource
from app.services import chat_service
from app.services.rag_service import ABSTAIN_MESSAGE
from tests.conftest import ScriptedLLM, fake_vector, make_pdf, signed_in_client

POLICY = b"# Policy\n\n## Maternity Leave\nEmployees get 20 weeks of paid maternity leave.\n"


@pytest.fixture
def api(monkeypatch):
    """TestClient whose chat endpoint uses scripted model output instead of paid OpenAI calls."""
    client = signed_in_client()
    state = {"llm": ScriptedLLM({"sufficient": True, "answer": "It is 20 weeks. [S1]"}), "external": None}

    def deps_for(db):
        def external(tool, args):
            if state["external"] is None:
                raise AssertionError("external tool called unexpectedly")
            return state["external"](tool, args)

        return RagDeps(
            db=db, embed_query=fake_vector, llm_json=state["llm"], call_external=external,
            top_k=6, candidate_k=30, similarity_threshold=0.05, rerank_threshold=0.15,
        )

    monkeypatch.setattr(chat_service, "default_deps", deps_for)
    client.state = state
    return client


def upload_md(api, name="policy.md", data=POLICY, **form):
    return api.post("/api/documents/upload", files={"file": (name, data, "text/markdown")}, data=form)


# ---- 1. health -------------------------------------------------------------------------
def test_health_endpoint(api):
    r = api.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["database"] is True
    assert body["external_tools"] == {"web_search": False, "doc_research": False, "extract_url": False}


def test_swagger_docs_are_exposed(api):
    assert api.get("/docs").status_code == 200
    assert api.get("/openapi.json").json()["info"]["title"] == "KnowledgeHub AI"


# ---- documents API -----------------------------------------------------------------------
def test_upload_list_get_delete_flow(api):
    r = upload_md(api)
    assert r.status_code == 201
    doc = r.json()
    assert doc["status"] == "processed" and doc["chunk_count"] >= 1 and len(doc["file_hash"]) == 64
    assert api.get("/api/documents").json()[0]["id"] == doc["id"]
    assert api.get(f"/api/documents/{doc['id']}").json()["filename"] == "policy.md"
    assert api.get(f"/api/documents/{doc['id']}/file").content == POLICY
    assert api.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert api.get(f"/api/documents/{doc['id']}").status_code == 404
    assert api.get("/api/documents").json() == []


def test_upload_error_codes(api):
    assert upload_md(api).status_code == 201
    assert upload_md(api, name="copy.md").status_code == 409  # duplicate content
    assert upload_md(api, name="x.exe", data=b"MZ").status_code == 400  # unsupported
    assert upload_md(api, name="fake.pdf", data=b"not a pdf").status_code == 400  # content mismatch


def test_document_search_and_status_filters(api):
    upload_md(api, "alpha.md", POLICY)
    upload_md(api, "beta.md", POLICY + b"\nExtra.")
    assert [d["filename"] for d in api.get("/api/documents?search=alp").json()] == ["alpha.md"]
    assert len(api.get("/api/documents?status=processed").json()) == 2
    assert api.get("/api/documents?status=failed").json() == []


def test_collections_and_assignment(api):
    c = api.post("/api/collections", json={"name": "HR"})
    assert c.status_code == 201
    assert api.post("/api/collections", json={"name": "HR"}).status_code == 409
    cid = c.json()["id"]
    doc = upload_md(api, collection_id=cid).json()
    assert doc["collection_id"] == cid
    cols = api.get("/api/collections").json()
    assert cols[0]["document_count"] == 1
    moved = api.patch(f"/api/documents/{doc['id']}/collection", json={"collection_id": None})
    assert moved.json()["collection_id"] is None


def test_stats_reflect_real_data_only(api):
    assert api.get("/api/stats").json()["total_documents"] == 0
    upload_md(api)
    s = api.get("/api/stats").json()
    assert s["total_documents"] == 1 and s["processed_documents"] == 1 and s["storage_bytes"] == len(POLICY)
    assert s["by_type"] == {"md": 1} and s["total_chunks"] >= 1


# ---- 14. chat + conversation persistence -----------------------------------------------------
def test_chat_persists_conversation_messages_and_sources(api):
    upload_md(api)
    r = api.post("/api/chat", json={"question": "How many weeks of maternity leave?"})
    assert r.status_code == 200
    body = r.json()
    msg = body["message"]
    assert "[policy.md | n/a | Policy > Maternity Leave]" in msg["content"]
    assert msg["sources"][0]["document_name"] == "policy.md" and "20 weeks" in msg["sources"][0]["excerpt"]
    assert msg["sources"][0]["relevance"] is not None

    # a brand-new DB session (simulating a restart) still sees everything
    with SessionLocal() as fresh:
        assert len(list(fresh.scalars(select(Message)))) == 2
        assert fresh.scalars(select(MessageSource)).one().page_number is None

    convs = api.get("/api/conversations").json()
    assert convs[0]["title"].startswith("How many weeks")
    detail = api.get(f"/api/conversations/{body['conversation_id']}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]


def test_followup_continues_same_conversation(api):
    upload_md(api)
    cid = api.post("/api/chat", json={"question": "maternity leave?"}).json()["conversation_id"]
    r = api.post("/api/chat", json={"question": "What about weeks?", "conversation_id": cid})
    assert r.json()["conversation_id"] == cid
    assert len(api.get(f"/api/conversations/{cid}").json()["messages"]) == 4
    assert "rewrite" in api.state["llm"].calls  # history triggered query rewriting


def test_abstention_is_exact_and_persisted(api):
    upload_md(api)
    msg = api.post("/api/chat", json={"question": "zebra savanna migration patterns"}).json()["message"]
    assert msg["content"] == ABSTAIN_MESSAGE and msg["abstained"] is True and msg["sources"] == []


def test_conversation_delete_cascades(api):
    upload_md(api)
    cid = api.post("/api/chat", json={"question": "maternity leave?"}).json()["conversation_id"]
    assert api.delete(f"/api/conversations/{cid}").status_code == 204
    assert api.get(f"/api/conversations/{cid}").status_code == 404
    with SessionLocal() as s:
        assert s.scalars(select(Message)).first() is None and s.scalars(select(MessageSource)).first() is None


def test_deleting_document_keeps_history_but_unlinks_sources(api):
    doc = upload_md(api).json()
    cid = api.post("/api/chat", json={"question": "maternity leave?"}).json()["conversation_id"]
    api.delete(f"/api/documents/{doc['id']}")
    src = api.get(f"/api/conversations/{cid}").json()["messages"][1]["sources"][0]
    assert src["document_id"] is None and src["chunk_id"] is None and src["document_name"] == "policy.md"


def test_chat_collection_filter_limits_retrieval(api):
    hr = api.post("/api/collections", json={"name": "HR"}).json()["id"]
    legal = api.post("/api/collections", json={"name": "Legal"}).json()["id"]
    upload_md(api, "hr.md", POLICY, collection_id=hr)
    upload_md(api, "legal.md", b"# Contract\n\nThe contract term is 12 months with termination clause.", collection_id=legal)
    in_legal = api.post("/api/chat", json={"question": "maternity leave weeks", "collection_ids": [legal]}).json()["message"]
    assert in_legal["abstained"] is True  # HR evidence is outside the selected collection
    in_hr = api.post("/api/chat", json={"question": "maternity leave weeks", "collection_ids": [hr]}).json()["message"]
    assert in_hr["abstained"] is False


def test_chat_validation_errors(api):
    assert api.post("/api/chat", json={"question": ""}).status_code == 422
    assert api.post("/api/chat", json={"question": "x", "external_tool": "shell"}).status_code == 422
    import uuid

    assert api.post("/api/chat", json={"question": "x", "conversation_id": str(uuid.uuid4())}).status_code == 404
    assert api.post("/api/chat", json={"question": "x", "external_tool": "extract_url"}).status_code == 400


# ---- external research is explicit, separate and honest ----------------------------------------
def test_external_research_is_separate_from_document_answers(api):
    upload_md(api)
    api.state["external"] = lambda tool, args: {
        "ok": True, "source_type": "external_research", "tool": tool,
        "results": [{"title": "pgvector docs", "url": "https://example.org/pgvector", "snippet": "..."}],
    }
    msg = api.post("/api/chat", json={"question": "pgvector documentation", "external_tool": "web_search"}).json()["message"]
    assert msg["source_type"] == "external" and msg["sources"] == []
    assert msg["external_results"]["results"][0]["url"] == "https://example.org/pgvector"
    assert "not from your uploaded documents" in msg["content"]


def test_failed_external_tool_is_reported_not_faked(api):
    def failing(tool, args):
        raise MCPToolFailure("TAVILY_API_KEY is not configured.")

    api.state["external"] = failing
    msg = api.post("/api/chat", json={"question": "latest pgvector", "external_tool": "web_search"}).json()["message"]
    assert "failed" in msg["content"] and "TAVILY_API_KEY" in msg["content"]
    assert msg["external_results"] is None and msg["sources"] == []


def test_policy_question_without_toggle_never_uses_external(api):
    upload_md(api)
    api.state["external"] = None  # any external call would raise AssertionError -> 502
    r = api.post("/api/chat", json={"question": "What does the company policy say about maternity leave? search the web"})
    assert r.status_code == 200 and r.json()["message"]["source_type"] == "documents"


def test_pdf_page_numbers_reach_the_api_response(api):
    api.post("/api/documents/upload", files={"file": ("h.pdf", make_pdf(["Alpha.", "Maternity leave is 20 weeks."]), "application/pdf")})
    src = api.post("/api/chat", json={"question": "maternity leave weeks"}).json()["message"]["sources"][0]
    assert src["page_number"] == 2
