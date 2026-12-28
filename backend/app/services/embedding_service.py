from openai import OpenAI

from app.config import get_settings

BATCH = 64


class EmbeddingError(Exception):
    pass


def _client() -> OpenAI:
    key = get_settings().openai_api_key
    if not key:
        raise EmbeddingError("OPENAI_API_KEY is not configured.")
    return OpenAI(api_key=key, timeout=60)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed texts in batches. Raises EmbeddingError on any failure (never returns partial results)."""
    if not texts:
        return []
    s = get_settings()
    client = _client()
    out: list[list[float]] = []
    try:
        for i in range(0, len(texts), BATCH):
            resp = client.embeddings.create(
                model=s.openai_embedding_model,
                input=texts[i : i + BATCH],
                dimensions=s.embedding_dimensions,
            )
            out.extend(d.embedding for d in resp.data)
    except Exception as exc:
        raise EmbeddingError(f"Embedding request failed: {type(exc).__name__}") from exc
    if len(out) != len(texts):
        raise EmbeddingError("Embedding count mismatch.")
    return out


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
