"""LangGraph node implementations. Each takes (state, deps) and returns a partial state update."""
import logging

from app.agents.state import RagDeps, RagState
from app.mcp.client import MCPToolFailure
from app.services import (
    citation_service,
    rag_service,
    reranking_service,
    retrieval_service,
    sheet_service,
)
from app.services.rag_service import ABSTAIN_MESSAGE

log = logging.getLogger(__name__)


def _trace(state: RagState, step: str) -> list[str]:
    return [*state.get("trace", []), step]


def question_input(state: RagState, deps: RagDeps) -> dict:
    q = (state.get("question") or "").strip()
    return {"question": q[:2000], "trace": _trace(state, "question_input")}


def conversation_context(state: RagState, deps: RagDeps) -> dict:
    # History is only used to interpret the question; it is never treated as evidence.
    return {"history": (state.get("history") or [])[-8:], "trace": _trace(state, "conversation_context")}


def query_processing(state: RagState, deps: RagDeps) -> dict:
    query = rag_service.rewrite_query(deps.llm_json, state["question"], state.get("history", []))
    return {"search_query": query, "trace": _trace(state, "query_processing")}


def retrieval(state: RagState, deps: RagDeps) -> dict:
    query = state["search_query"]
    emb = deps.embed_query(query)
    candidates = retrieval_service.hybrid_search(
        deps.db,
        query,
        emb,
        deps.candidate_k,
        collection_ids=state.get("collection_ids"),
        document_ids=state.get("document_ids"),
        owner_id=state.get("owner_id"),
    )
    return {"candidates": candidates, "trace": _trace(state, "retrieval")}


def reranking(state: RagState, deps: RagDeps) -> dict:
    ranked = reranking_service.rerank(state["search_query"], state.get("candidates", []))
    context = reranking_service.select_context(ranked, deps.top_k, deps.rerank_threshold)
    # Absolute semantic floor: a chunk with weak vector similarity AND no keyword support is dropped.
    context = [
        c for c in context if c.vector_sim >= deps.similarity_threshold or c.fts_rank_pos is not None
    ]
    # Structured spreadsheet evidence: exact computed values attached to real chunks.
    doc_ids = list({c.document_id for c in context})
    if doc_ids:
        for ev in sheet_service.compute_evidence(deps.db, state["question"], doc_ids):
            for c in context:
                if c.document_id == ev.document_id and c.metadata.get("sheet") == ev.sheet_name:
                    c.notes.append(ev.text)
                    break
    return {"ranked": ranked, "context": context, "trace": _trace(state, "reranking")}


def evidence_validation(state: RagState, deps: RagDeps) -> dict:
    return {"trace": _trace(state, "evidence_validation")}


def route_after_evidence(state: RagState) -> str:
    return "answer_generation" if state.get("context") else "abstain"


def answer_generation(state: RagState, deps: RagDeps) -> dict:
    draft = rag_service.generate_answer(
        deps.llm_json, state["question"], state["context"], state.get("history", [])
    )
    return {"draft": draft, "trace": _trace(state, "answer_generation")}


def citation_validation(state: RagState, deps: RagDeps) -> dict:
    draft = state["draft"]
    if not draft.get("sufficient") or not draft.get("answer"):
        return {"answer": ABSTAIN_MESSAGE, "abstained": True, "citations": [], "trace": _trace(state, "citation_validation:abstain")}
    result = citation_service.validate_and_render(draft["answer"], state["context"])
    if not result.valid:
        log.info("Citation validation failed: %s", result.problems)
        return {
            "answer": ABSTAIN_MESSAGE,
            "abstained": True,
            "citations": [],
            "trace": _trace(state, "citation_validation:rejected"),
        }
    cited = [state["context"][i - 1] for i in result.used]
    return {
        "answer": result.text,
        "abstained": False,
        "citations": cited,
        "trace": _trace(state, "citation_validation:ok"),
    }


def abstain(state: RagState, deps: RagDeps) -> dict:
    return {"answer": ABSTAIN_MESSAGE, "abstained": True, "citations": [], "trace": _trace(state, "abstain")}


def external_research(state: RagState, deps: RagDeps) -> dict:
    """Runs only when the user explicitly chose an external tool. Failures are reported, not hidden."""
    tool = state["external_tool"]
    try:
        result = deps.call_external(tool, state.get("external_args", {}))
    except MCPToolFailure as exc:
        return {
            "answer": f"The external research tool failed: {exc}",
            "source_type": "external",
            "abstained": False,
            "error": str(exc),
            "citations": [],
            "external_result": None,
            "trace": _trace(state, "external_research:failed"),
        }
    return {
        "answer": "External research results (not from your uploaded documents):",
        "source_type": "external",
        "abstained": False,
        "citations": [],
        "external_result": result,
        "trace": _trace(state, "external_research:ok"),
    }


def final_response(state: RagState, deps: RagDeps) -> dict:
    return {"source_type": state.get("source_type", "documents"), "trace": _trace(state, "final_response")}
