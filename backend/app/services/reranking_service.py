"""Local reranking: no paid API. Blends semantic similarity, BM25 and query-term coverage.

An optional cross-encoder (sentence-transformers) can be enabled with USE_CROSS_ENCODER=true;
it is not a default dependency.
"""
import logging
from collections import defaultdict

from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.services.retrieval_service import Candidate, keywords, tokenize

log = logging.getLogger(__name__)

W_VECTOR, W_BM25, W_COVER = 0.55, 0.25, 0.20

_cross_encoder = None


def _get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder  # optional dependency

        _cross_encoder = CrossEncoder(get_settings().reranker_model)
    return _cross_encoder


def _coverage(query_terms: list[str], chunk_tokens: set[str]) -> float:
    if not query_terms:
        return 0.0
    uniq = list(dict.fromkeys(query_terms))
    return sum(1 for t in uniq if t in chunk_tokens) / len(uniq)


def rerank(query: str, candidates: list[Candidate]) -> list[Candidate]:
    """Assign rerank_score in [0, 1] and return candidates sorted by it."""
    if not candidates:
        return []
    q_terms = keywords(query)
    tokenized = [tokenize(c.text + " " + (c.section_heading or "")) for c in candidates]

    bm25_norm = [0.0] * len(candidates)
    if q_terms:
        scores = BM25Okapi(tokenized).get_scores(q_terms)
        top = max(scores) if len(scores) else 0
        if top > 0:
            bm25_norm = [float(s) / float(top) for s in scores]

    for c, toks, b in zip(candidates, tokenized, bm25_norm):
        cover = _coverage(q_terms, set(toks))
        sim = max(0.0, min(1.0, c.vector_sim))
        c.rerank_score = W_VECTOR * sim + W_BM25 * b + W_COVER * cover

    settings = get_settings()
    if settings.use_cross_encoder:
        try:
            ce = _get_cross_encoder()
            raw = ce.predict([(query, c.text) for c in candidates])
            for c, r in zip(candidates, raw):
                ce_score = 1 / (1 + pow(2.718281828, -float(r)))
                c.rerank_score = 0.7 * ce_score + 0.3 * c.rerank_score
        except Exception as exc:  # fall back to local scoring, but say so
            log.warning("Cross-encoder unavailable (%s); using local reranker.", type(exc).__name__)

    return sorted(candidates, key=lambda c: c.rerank_score, reverse=True)


def select_context(
    ranked: list[Candidate], top_k: int, threshold: float, max_chars: int = 12000
) -> list[Candidate]:
    """Apply the relevance threshold, drop near-duplicates, and keep every relevant document represented."""
    passing = [c for c in ranked if c.rerank_score >= threshold]
    seen_texts: set[str] = set()
    unique: list[Candidate] = []
    for c in passing:
        key = " ".join(c.text.lower().split())[:300]
        if key in seen_texts:
            continue
        seen_texts.add(key)
        unique.append(c)

    # Multi-document support: best chunk of each relevant document first, then fill by score.
    best_per_doc: dict = {}
    for c in unique:
        best_per_doc.setdefault(c.document_id, c)
    chosen = list(best_per_doc.values())[:top_k]
    chosen_ids = {c.chunk_id for c in chosen}
    for c in unique:
        if len(chosen) >= top_k:
            break
        if c.chunk_id not in chosen_ids:
            chosen.append(c)
            chosen_ids.add(c.chunk_id)

    chosen.sort(key=lambda c: c.rerank_score, reverse=True)
    out, total = [], 0
    for c in chosen:
        if total + len(c.text) > max_chars and out:
            break
        out.append(c)
        total += len(c.text)
    return out
