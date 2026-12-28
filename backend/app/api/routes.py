import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.api.deps import bearer_token, current_user
from app.database import get_db
from app.models import Collection, Conversation, Document, DocumentChunk, User
from app.schemas.api import (
    AuthResponse,
    ChatRequest,
    ChatResponse,
    CollectionCreate,
    CollectionOut,
    ConversationDetail,
    ConversationSummary,
    DocumentCollectionUpdate,
    DocumentOut,
    LoginRequest,
    MessageOut,
    RegisterRequest,
    StatsOut,
    UserOut,
)
from app.services import auth_service, chat_service, document_service
from app.services.auth_service import AuthError
from app.services.chat_service import ChatError
from app.services.document_service import DocumentError, DuplicateDocument

router = APIRouter(prefix="/api")  # public: health and authentication only
secured = APIRouter(prefix="/api", dependencies=[Depends(current_user)])  # everything else needs a login


@router.get("/health", tags=["system"])
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    s = get_settings()
    body = {
        "status": "ok" if db_ok else "degraded",
        "database": db_ok,
        "openai_configured": bool(s.openai_api_key),
        "external_tools": {
            "web_search": bool(s.tavily_api_key),
            "doc_research": bool(s.tavily_api_key),
            "extract_url": bool(s.firecrawl_api_key),
        },
    }
    if not db_ok:
        raise HTTPException(status_code=503, detail=body)
    return body


# ---------------- authentication ----------------
@router.post("/auth/register", response_model=AuthResponse, status_code=201, tags=["auth"])
def register(body: RegisterRequest, db: Session = Depends(get_db)):
    try:
        auth_service.register(db, body.email, body.password, body.display_name)
        user, token = auth_service.login(db, body.email, body.password)
    except AuthError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    return AuthResponse(token=token, user=UserOut.model_validate(user))


@router.post("/auth/login", response_model=AuthResponse, tags=["auth"])
def login(body: LoginRequest, db: Session = Depends(get_db)):
    try:
        user, token = auth_service.login(db, body.email, body.password)
    except AuthError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    return AuthResponse(token=token, user=UserOut.model_validate(user))


@router.post("/auth/logout", status_code=204, tags=["auth"])
def logout(token: str = Depends(bearer_token), db: Session = Depends(get_db)):
    auth_service.logout(db, token)


@secured.get("/auth/me", response_model=UserOut, tags=["auth"])
def me(user: User = Depends(current_user)):
    return user


@secured.get("/stats", response_model=StatsOut, tags=["system"])
def stats(db: Session = Depends(get_db), user: User = Depends(current_user)):
    mine = Document.owner_id == user.id
    by_status = dict(db.execute(select(Document.status, func.count()).where(mine).group_by(Document.status)).all())
    by_type = dict(db.execute(select(Document.file_type, func.count()).where(mine).group_by(Document.file_type)).all())
    recent_docs = list(db.scalars(select(Document).where(mine).order_by(Document.created_at.desc()).limit(5)))
    recent_convs = list(
        db.scalars(
            select(Conversation).where(Conversation.owner_id == user.id).order_by(Conversation.updated_at.desc()).limit(5)
        )
    )
    return StatsOut(
        total_documents=sum(by_status.values()),
        processed_documents=by_status.get("processed", 0),
        processing_documents=by_status.get("processing", 0),
        failed_documents=by_status.get("failed", 0),
        total_conversations=db.scalar(select(func.count()).select_from(Conversation).where(Conversation.owner_id == user.id)) or 0,
        total_chunks=db.scalar(
            select(func.count()).select_from(DocumentChunk).join(Document, Document.id == DocumentChunk.document_id).where(mine)
        )
        or 0,
        storage_bytes=document_service.storage_bytes(db, user.id),
        by_type=by_type,
        recent_documents=[DocumentOut.model_validate(d) for d in recent_docs],
        recent_conversations=[ConversationSummary.model_validate(c) for c in recent_convs],
    )


# ---------------- documents ----------------
@secured.post("/documents/upload", response_model=DocumentOut, status_code=201, tags=["documents"])
async def upload_document(
    file: UploadFile = File(...),
    collection_id: uuid.UUID | None = Form(default=None),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    limit = get_settings().max_upload_bytes
    data = bytearray()
    while chunk := await file.read(1024 * 1024):
        data.extend(chunk)
        if len(data) > limit:
            raise HTTPException(413, f"File exceeds the {get_settings().max_upload_size_mb} MB limit.")
    try:
        return document_service.upload_document(
            db, file.filename or "document", bytes(data), collection_id, owner_id=user.id
        )
    except DuplicateDocument as exc:
        raise HTTPException(409, str(exc)) from exc
    except DocumentError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@secured.get("/documents", response_model=list[DocumentOut], tags=["documents"])
def list_documents(
    search: str | None = None,
    status: str | None = None,
    collection_id: uuid.UUID | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    return document_service.list_documents(db, search, status, collection_id, owner_id=user.id)


@secured.get("/documents/{document_id}", response_model=DocumentOut, tags=["documents"])
def get_document(document_id: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(current_user)):
    try:
        return document_service.get_owned_document(db, document_id, user.id)
    except DocumentError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@secured.get("/documents/{document_id}/file", tags=["documents"])
def download_document(document_id: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Download the original file (used by 'open cited source')."""
    doc = db.get(Document, document_id)
    if not doc or doc.owner_id != user.id or not Path(doc.file_path).exists():
        raise HTTPException(404, "Document file not found.")
    return FileResponse(doc.file_path, filename=doc.filename)


@secured.patch("/documents/{document_id}/collection", response_model=DocumentOut, tags=["documents"])
def set_document_collection(
    document_id: uuid.UUID,
    body: DocumentCollectionUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    try:
        return document_service.assign_collection(db, document_id, body.collection_id, user.id)
    except DocumentError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@secured.delete("/documents/{document_id}", status_code=204, tags=["documents"])
def delete_document(document_id: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(current_user)):
    try:
        document_service.delete_document(db, document_id, user.id)
    except DocumentError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


# ---------------- collections ----------------
def _collection_out(db: Session, c: Collection, owner_id: uuid.UUID) -> CollectionOut:
    n = (
        db.scalar(
            select(func.count()).select_from(Document).where(Document.collection_id == c.id, Document.owner_id == owner_id)
        )
        or 0
    )
    return CollectionOut(
        id=c.id, name=c.name, description=c.description, created_at=c.created_at, document_count=n
    )


@secured.get("/collections", response_model=list[CollectionOut], tags=["collections"])
def list_collections(db: Session = Depends(get_db), user: User = Depends(current_user)):
    return [_collection_out(db, c, user.id) for c in db.scalars(select(Collection).order_by(Collection.name))]


@secured.post("/collections", response_model=CollectionOut, status_code=201, tags=["collections"])
def create_collection(body: CollectionCreate, db: Session = Depends(get_db), user: User = Depends(current_user)):
    c = Collection(name=body.name.strip(), description=body.description)
    db.add(c)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "A collection with this name already exists.")
    return _collection_out(db, c, user.id)


# ---------------- chat ----------------
@secured.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(body: ChatRequest, db: Session = Depends(get_db), user: User = Depends(current_user)):
    try:
        conv, msg = chat_service.send_message(
            db,
            body.question,
            body.conversation_id,
            body.collection_ids,
            body.document_ids,
            body.external_tool,
            body.external_url,
            owner_id=user.id,
        )
    except ChatError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    return ChatResponse(conversation_id=conv.id, message=MessageOut.model_validate(msg))


@secured.get("/conversations", response_model=list[ConversationSummary], tags=["chat"])
def list_conversations(db: Session = Depends(get_db), user: User = Depends(current_user)):
    return chat_service.list_conversations(db, user.id)


@secured.get("/conversations/{conversation_id}", response_model=ConversationDetail, tags=["chat"])
def get_conversation(conversation_id: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(current_user)):
    try:
        return chat_service.get_conversation(db, conversation_id, user.id)
    except ChatError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@secured.delete("/conversations/{conversation_id}", status_code=204, tags=["chat"])
def delete_conversation(conversation_id: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(current_user)):
    try:
        chat_service.delete_conversation(db, conversation_id, user.id)
    except ChatError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
