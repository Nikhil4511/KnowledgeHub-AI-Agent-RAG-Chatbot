from dataclasses import dataclass, field
from typing import Any, Callable, TypedDict

from sqlalchemy.orm import Session

from app.services.retrieval_service import Candidate


class RagState(TypedDict, total=False):
    # input
    question: str
    history: list[dict]
    collection_ids: list | None
    document_ids: list | None
    owner_id: object | None  # signed-in user's id; scopes all retrieval
    external_tool: str | None  # None, or web_search | extract_url | doc_research (explicit user choice)
    external_args: dict
    # pipeline
    search_query: str
    candidates: list[Candidate]
    ranked: list[Candidate]
    context: list[Candidate]
    draft: dict
    # output
    answer: str
    source_type: str  # documents | external
    abstained: bool
    citations: list[Candidate]
    external_result: dict | None
    error: str | None
    trace: list[str]


@dataclass
class RagDeps:
    """Injected collaborators so the graph is testable without paid APIs."""

    db: Session
    embed_query: Callable[[str], list[float]]
    llm_json: Callable[[list], dict]
    call_external: Callable[[str, dict], dict]
    top_k: int
    candidate_k: int
    similarity_threshold: float
    rerank_threshold: float
    extras: dict[str, Any] = field(default_factory=dict)
