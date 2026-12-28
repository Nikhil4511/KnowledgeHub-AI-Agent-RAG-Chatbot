from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    database_url: str = "postgresql+psycopg://knowledgehub:change_me@localhost:5432/knowledgehub"

    upload_dir: str = "/data/uploads"
    max_upload_size_mb: int = 25
    chunk_size: int = 1000
    chunk_overlap: int = 150

    top_k: int = 6
    candidate_k: int = 30
    similarity_threshold: float = 0.25
    rerank_threshold: float = 0.15
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_cross_encoder: bool = False

    tavily_api_key: str = ""
    firecrawl_api_key: str = ""
    mcp_tool_timeout_seconds: int = 20

    allow_registration: bool = True
    session_days: int = 7

    app_env: str = "development"
    log_level: str = "INFO"

    @field_validator("openai_api_key", "tavily_api_key", "firecrawl_api_key", mode="before")
    @classmethod
    def _clean_key(cls, v):
        # Tolerate stray whitespace or quotes copied into .env; blank means 'not configured'.
        return str(v or "").strip().strip("'\"").strip()

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
