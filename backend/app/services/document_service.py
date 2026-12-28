"""Document ingestion: validate, dedupe, store, extract, chunk, embed, persist."""
import logging
import uuid
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Collection, Document, DocumentChunk, SheetTable
from app.services import chunking_service, embedding_service, extraction_service
from app.utils.files import sanitize_filename, sha256_hex

log = logging.getLogger(__name__)


class DocumentError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class DuplicateDocument(DocumentError):
    def __init__(self, existing: Document):
        super().__init__(f"This file was already uploaded as '{existing.filename}'.", 409)
        self.existing = existing


def upload_document(
    db: Session,
    filename: str,
    data: bytes,
    collection_id: uuid.UUID | None = None,
    owner_id: uuid.UUID | None = None,
) -> Document:
    s = get_settings()
    safe_name = sanitize_filename(filename)
    file_type = extraction_service.file_type_from_name(safe_name)

    if file_type not in extraction_service.SUPPORTED_TYPES:
        raise DocumentError(
            f"Unsupported file type '.{file_type}'. Supported: "
            + ", ".join(sorted(extraction_service.SUPPORTED_TYPES))
        )
    if len(data) > s.max_upload_bytes:
        raise DocumentError(f"File exceeds the {s.max_upload_size_mb} MB limit.", 413)
    try:
        extraction_service.validate_content(file_type, data)
    except extraction_service.ExtractionError as exc:
        raise DocumentError(str(exc)) from exc

    if collection_id and not db.get(Collection, collection_id):
        raise DocumentError("Collection not found.", 404)

    file_hash = sha256_hex(data)
    existing = db.scalar(select(Document).where(Document.file_hash == file_hash, Document.owner_id == owner_id))
    if existing:
        raise DuplicateDocument(existing)

    doc_id = uuid.uuid4()
    upload_dir = Path(s.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / f"{doc_id}.{file_type}"
    stored_path.write_bytes(data)

    doc = Document(
        id=doc_id,
        filename=safe_name,
        file_hash=file_hash,
        file_path=str(stored_path),
        file_type=file_type,
        file_size=len(data),
        status="processing",
        collection_id=collection_id,
        owner_id=owner_id,
    )
    db.add(doc)
    db.commit()

    try:
        _process(db, doc, data)
    except Exception as exc:
        db.rollback()
        log.warning("Processing failed for document %s: %s", doc_id, type(exc).__name__)
        # Remove partial chunks, mark failed with a safe message.
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).delete()
        db.query(SheetTable).filter(SheetTable.document_id == doc_id).delete()
        doc = db.get(Document, doc_id)
        doc.status = "failed"
        doc.error_message = str(exc)[:500]
        doc.chunk_count = 0
        db.commit()
        # A failed file must not block re-upload after the cause is fixed.
        stored_path.unlink(missing_ok=True)
        db.delete(doc)
        db.commit()
        raise DocumentError(f"Processing failed: {exc}", 422) from exc
    return doc


def _process(db: Session, doc: Document, data: bytes) -> None:
    s = get_settings()
    result = extraction_service.extract(doc.file_type, data)
    chunks = chunking_service.chunk_segments(result.segments, s.chunk_size, s.chunk_overlap)
    if not chunks:
        raise extraction_service.ExtractionError("No content could be chunked.")

    embed_inputs = [
        (f"{c.section_heading}\n{c.text}" if c.section_heading else c.text) for c in chunks
    ]
    vectors = embedding_service.embed_texts(embed_inputs)

    for i, (c, vec) in enumerate(zip(chunks, vectors)):
        db.add(
            DocumentChunk(
                document_id=doc.id,
                chunk_index=i,
                chunk_text=c.text,
                embedding=vec,
                page_number=c.page_number,
                section_heading=c.section_heading,
                chunk_metadata=c.metadata,
            )
        )
    for sheet in result.sheets:
        db.add(
            SheetTable(
                document_id=doc.id,
                sheet_name=sheet.sheet_name,
                columns=sheet.columns,
                rows=sheet.rows,
            )
        )
    doc.chunk_count = len(chunks)
    doc.page_count = result.page_count
    doc.status = "processed"
    db.commit()  # single transaction: chunks, sheets and status land together or not at all


def list_documents(
    db: Session,
    search: str | None = None,
    status: str | None = None,
    collection_id: uuid.UUID | None = None,
    owner_id: uuid.UUID | None = None,
) -> list[Document]:
    q = select(Document).order_by(Document.created_at.desc())
    if owner_id is not None:
        q = q.where(Document.owner_id == owner_id)
    if search:
        q = q.where(Document.filename.ilike(f"%{search}%"))
    if status:
        q = q.where(Document.status == status)
    if collection_id:
        q = q.where(Document.collection_id == collection_id)
    return list(db.scalars(q))


def get_owned_document(db: Session, doc_id: uuid.UUID, owner_id: uuid.UUID | None) -> Document:
    doc = db.get(Document, doc_id)
    # Another user's document is reported as not found so its existence is not revealed.
    if not doc or (owner_id is not None and doc.owner_id != owner_id):
        raise DocumentError("Document not found.", 404)
    return doc


def delete_document(db: Session, doc_id: uuid.UUID, owner_id: uuid.UUID | None = None) -> None:
    doc = get_owned_document(db, doc_id, owner_id)
    path = Path(doc.file_path)
    db.delete(doc)  # chunks and sheet tables cascade; message sources are set to NULL
    db.commit()
    path.unlink(missing_ok=True)


def assign_collection(
    db: Session, doc_id: uuid.UUID, collection_id: uuid.UUID | None, owner_id: uuid.UUID | None = None
) -> Document:
    doc = get_owned_document(db, doc_id, owner_id)
    if collection_id and not db.get(Collection, collection_id):
        raise DocumentError("Collection not found.", 404)
    doc.collection_id = collection_id
    db.commit()
    return doc


def storage_bytes(db: Session, owner_id: uuid.UUID | None = None) -> int:
    q = select(func.coalesce(func.sum(Document.file_size), 0))
    if owner_id is not None:
        q = q.where(Document.owner_id == owner_id)
    return int(db.scalar(q) or 0)
