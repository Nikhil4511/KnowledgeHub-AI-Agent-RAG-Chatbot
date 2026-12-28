"""Hybrid retrieval: pgvector cosine search + PostgreSQL full-text search, fused with RRF."""
import re
import uuid
from dataclasses import dataclass, field

from sqlalchemy import func, literal, select, text
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk

RRF_K = 60

STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or that the this to was "
    "were what when where which who whom why will with does do did about can could should would "
    "me my our we you your their there than then so if into per any all".split()
)


def tokenize(text_: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text_.lower())]


def keywords(text_: str) -> list[str]:
    return [t for t in tokenize(text_) if t not in STOPWORDS and len(t) > 1]


@dataclass
class Candidate:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    text: str
    page_number: int | None
    section_heading: str | None
    metadata: dict
    vector_sim: float = 0.0
    fts_rank: float = 0.0
    vector_rank: int | None = None
    fts_rank_pos: int | None = None
    rrf: float = 0.0
    rerank_score: float = 0.0
    notes: list[str] = field(default_factory=list)  # deterministic evidence (e.g. spreadsheet math)


def _base_filters(stmt, collection_ids, document_ids, owner_id=None):
    stmt = stmt.join(Document, Document.id == DocumentChunk.document_id).where(
        Document.status == "processed"
    )
    # The API always passes the signed-in user; None is only for internal tools such as evaluation.
    if owner_id is not None:
        stmt = stmt.where(Document.owner_id == owner_id)
    if collection_ids:
        stmt = stmt.where(Document.collection_id.in_(collection_ids))
    if document_ids:
        stmt = stmt.where(Document.id.in_(document_ids))
    return stmt


def _to_candidate(chunk: DocumentChunk, filename: str) -> Candidate:
    return Candidate(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        document_name=filename,
        text=chunk.chunk_text,
        page_number=chunk.page_number,
        section_heading=chunk.section_heading,
        metadata=chunk.chunk_metadata or {},
    )


def vector_search(
    db: Session, query_embedding: list[float], limit: int, collection_ids=None, document_ids=None, owner_id=None
) -> list[Candidate]:
    db.execute(text("SET LOCAL hnsw.ef_search = 100"))
    dist = DocumentChunk.embedding.cosine_distance(query_embedding)
    stmt = select(DocumentChunk, Document.filename, (1 - dist).label("sim"))
    stmt = _base_filters(stmt, collection_ids, document_ids, owner_id).order_by(dist).limit(limit)
    out = []
    for rank, (chunk, filename, sim) in enumerate(db.execute(stmt).all(), start=1):
        c = _to_candidate(chunk, filename)
        c.vector_sim = float(sim)
        c.vector_rank = rank
        out.append(c)
    return out


def fulltext_search(
    db: Session, query: str, limit: int, collection_ids=None, document_ids=None, owner_id=None
) -> list[Candidate]:
    terms = keywords(query)
    if not terms:
        return []
    # OR semantics so a long question still matches chunks containing some of its terms.
    tsquery = func.to_tsquery("english", " | ".join(dict.fromkeys(terms)))
    rank = func.ts_rank_cd(DocumentChunk.search_vector, tsquery)
    stmt = select(DocumentChunk, Document.filename, rank.label("rank"))
    stmt = _base_filters(stmt, collection_ids, document_ids, owner_id).where(
        DocumentChunk.search_vector.op("@@")(tsquery)
    )
    stmt = stmt.order_by(rank.desc()).limit(limit)
    out = []
    for pos, (chunk, filename, r) in enumerate(db.execute(stmt).all(), start=1):
        c = _to_candidate(chunk, filename)
        c.fts_rank = float(r)
        c.fts_rank_pos = pos
        out.append(c)
    return out


def fuse(vector_hits: list[Candidate], fts_hits: list[Candidate]) -> list[Candidate]:
    """Reciprocal Rank Fusion over both result lists; keeps every signal on the candidate."""
    merged: dict[uuid.UUID, Candidate] = {}
    for hit in vector_hits:
        merged[hit.chunk_id] = hit
    for hit in fts_hits:
        if hit.chunk_id in merged:
            merged[hit.chunk_id].fts_rank = hit.fts_rank
            merged[hit.chunk_id].fts_rank_pos = hit.fts_rank_pos
        else:
            merged[hit.chunk_id] = hit
    for c in merged.values():
        if c.vector_rank:
            c.rrf += 1.0 / (RRF_K + c.vector_rank)
        if c.fts_rank_pos:
            c.rrf += 1.0 / (RRF_K + c.fts_rank_pos)
    return sorted(merged.values(), key=lambda c: c.rrf, reverse=True)


def hybrid_search(
    db: Session,
    query: str,
    query_embedding: list[float],
    candidate_k: int,
    collection_ids=None,
    document_ids=None,
    owner_id=None,
) -> list[Candidate]:
    v = vector_search(db, query_embedding, candidate_k, collection_ids, document_ids, owner_id)
    f = fulltext_search(db, query, candidate_k, collection_ids, document_ids, owner_id)
    candidates = fuse(v, f)
    # Chunks found only by full-text have no vector score yet; compute it so thresholds stay comparable.
    missing = [c for c in candidates if c.vector_rank is None]
    if missing:
        sims = db.execute(
            select(DocumentChunk.id, (1 - DocumentChunk.embedding.cosine_distance(query_embedding))).where(
                DocumentChunk.id.in_([c.chunk_id for c in missing])
            )
        ).all()
        sim_map = {cid: float(s) for cid, s in sims}
        for c in missing:
            c.vector_sim = sim_map.get(c.chunk_id, 0.0)
    return candidates
