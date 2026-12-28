"""Chat orchestration: load history, run the LangGraph pipeline, persist messages and sources."""
import asyncio
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.graph import build_graph
from app.agents.state import RagDeps
from app.config import get_settings
from app.mcp import client as mcp_client
from app.models import Conversation, Message, MessageSource
from app.services import embedding_service, rag_service

EXTERNAL_TOOLS = {"web_search", "extract_url", "doc_research"}


class ChatError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def _external_args(tool: str, question: str, url: str | None) -> dict:
    if tool == "web_search":
        return {"query": question}
    if tool == "doc_research":
        return {"topic": question}
    if not url:
        raise ChatError("A URL is required for webpage extraction.")
    return {"url": url}


def default_deps(db: Session) -> RagDeps:
    s = get_settings()
    return RagDeps(
        db=db,
        embed_query=embedding_service.embed_query,
        llm_json=rag_service.default_llm_json,
        call_external=lambda tool, args: asyncio.run(mcp_client.call_tool(tool, args)),
        top_k=s.top_k,
        candidate_k=s.candidate_k,
        similarity_threshold=s.similarity_threshold,
        rerank_threshold=s.rerank_threshold,
    )


def _title_from(question: str) -> str:
    t = " ".join(question.split())
    return (t[:60] + "...") if len(t) > 60 else t


def send_message(
    db: Session,
    question: str,
    conversation_id: uuid.UUID | None = None,
    collection_ids: list[uuid.UUID] | None = None,
    document_ids: list[uuid.UUID] | None = None,
    external_tool: str | None = None,
    external_url: str | None = None,
    deps: RagDeps | None = None,
    owner_id: uuid.UUID | None = None,
) -> tuple[Conversation, Message]:
    question = question.strip()
    if not question:
        raise ChatError("Question must not be empty.")
    if external_tool and external_tool not in EXTERNAL_TOOLS:
        raise ChatError(f"Unknown external tool '{external_tool}'.")
    # Validate tool arguments up front so a bad request never persists a half-finished conversation.
    external_args = _external_args(external_tool, question, external_url) if external_tool else {}

    if conversation_id:
        conv = get_conversation(db, conversation_id, owner_id)
    else:
        conv = Conversation(title=_title_from(question), owner_id=owner_id)
        db.add(conv)
        db.flush()

    history = [
        {"role": m.role, "content": m.content}
        for m in db.scalars(
            select(Message).where(Message.conversation_id == conv.id).order_by(Message.created_at)
        )
    ]

    user_msg = Message(
        conversation_id=conv.id,
        role="user",
        content=question,
        source_type="external" if external_tool else "documents",
    )
    db.add(user_msg)
    db.commit()

    deps = deps or default_deps(db)
    graph = build_graph(deps)
    try:
        state = graph.invoke(
            {
                "question": question,
                "history": history,
                "collection_ids": collection_ids or None,
                "document_ids": document_ids or None,
                "owner_id": owner_id,
                "external_tool": external_tool,
                "external_args": external_args,
                "trace": [],
            }
        )
    except embedding_service.EmbeddingError as exc:
        db.rollback()
        raise ChatError(f"Could not search your documents: {exc}", 503) from exc
    except Exception as exc:
        db.rollback()
        raise ChatError(f"The assistant could not complete this request ({type(exc).__name__}).", 502) from exc

    source_type = state.get("source_type", "documents")
    assistant = Message(
        conversation_id=conv.id,
        role="assistant",
        content=state["answer"],
        source_type=source_type,
        abstained=bool(state.get("abstained")),
        external_results=state.get("external_result"),
    )
    db.add(assistant)
    db.flush()
    for c in state.get("citations", []):
        db.add(
            MessageSource(
                message_id=assistant.id,
                document_id=c.document_id,
                chunk_id=c.chunk_id,
                page_number=c.page_number,
                document_name=c.document_name,
                section_heading=c.section_heading,
                excerpt=c.text[:1500],
                relevance=round(c.rerank_score, 4),
            )
        )
    db.commit()
    db.refresh(assistant)
    return conv, assistant


def list_conversations(db: Session, owner_id: uuid.UUID | None = None) -> list[Conversation]:
    q = select(Conversation).order_by(Conversation.updated_at.desc())
    if owner_id is not None:
        q = q.where(Conversation.owner_id == owner_id)
    return list(db.scalars(q))


def get_conversation(db: Session, conversation_id: uuid.UUID, owner_id: uuid.UUID | None = None) -> Conversation:
    conv = db.get(Conversation, conversation_id)
    # Someone else's conversation looks exactly like a missing one.
    if not conv or (owner_id is not None and conv.owner_id != owner_id):
        raise ChatError("Conversation not found.", 404)
    return conv


def delete_conversation(db: Session, conversation_id: uuid.UUID, owner_id: uuid.UUID | None = None) -> None:
    conv = get_conversation(db, conversation_id, owner_id)
    db.delete(conv)
    db.commit()
