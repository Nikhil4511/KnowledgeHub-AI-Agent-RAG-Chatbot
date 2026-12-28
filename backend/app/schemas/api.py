import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class CollectionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=500)


class CollectionOut(ORM):
    id: uuid.UUID
    name: str
    description: str | None
    created_at: datetime
    document_count: int = 0


class DocumentOut(ORM):
    id: uuid.UUID
    filename: str
    file_type: str
    file_hash: str
    file_size: int
    status: str
    error_message: str | None
    page_count: int | None
    chunk_count: int
    collection_id: uuid.UUID | None
    created_at: datetime


class DocumentCollectionUpdate(BaseModel):
    collection_id: uuid.UUID | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: uuid.UUID | None = None
    collection_ids: list[uuid.UUID] | None = None
    document_ids: list[uuid.UUID] | None = None
    # Explicit user opt-in for external research. Never inferred from text.
    external_tool: Literal["web_search", "extract_url", "doc_research"] | None = None
    external_url: str | None = Field(default=None, max_length=2048)


class SourceOut(ORM):
    id: uuid.UUID
    document_id: uuid.UUID | None
    chunk_id: uuid.UUID | None
    document_name: str
    page_number: int | None
    section_heading: str | None
    excerpt: str
    relevance: float | None


class MessageOut(ORM):
    id: uuid.UUID
    role: str
    content: str
    source_type: str
    abstained: bool
    external_results: dict | None
    created_at: datetime
    sources: list[SourceOut] = []


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    message: MessageOut


class ConversationSummary(ORM):
    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationSummary):
    messages: list[MessageOut]


class StatsOut(BaseModel):
    total_documents: int
    processed_documents: int
    processing_documents: int
    failed_documents: int
    total_conversations: int
    total_chunks: int
    storage_bytes: int
    by_type: dict[str, int]
    recent_documents: list[DocumentOut]
    recent_conversations: list[ConversationSummary]


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)
    display_name: str = Field(default="", max_length=100)


class LoginRequest(BaseModel):
    email: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class UserOut(ORM):
    id: uuid.UUID
    email: str
    display_name: str


class AuthResponse(BaseModel):
    token: str
    user: UserOut
