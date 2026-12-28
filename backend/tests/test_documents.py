from pathlib import Path

import pytest
from sqlalchemy import func, select, text

from app.models import Document, DocumentChunk, SheetTable
from app.services import chunking_service, document_service, embedding_service, extraction_service
from app.services.extraction_service import ExtractionError, Segment
from tests.conftest import DIM, make_docx, make_pdf, make_pptx, make_xlsx


# ---- 2. file validation -------------------------------------------------------
def test_rejects_unsupported_extension(upload):
    with pytest.raises(document_service.DocumentError, match="Unsupported"):
        upload("malware.exe", b"MZ....")


@pytest.mark.parametrize(
    "name,data",
    [("a.pdf", b"just text"), ("a.docx", b"not a zip"), ("a.xlsx", b"PK\x03\x04junk"), ("a.txt", b"\x00\x01\x02")],
)
def test_rejects_content_that_does_not_match_extension(upload, name, data):
    with pytest.raises(document_service.DocumentError):
        upload(name, data)


def test_rejects_empty_file(upload):
    with pytest.raises(document_service.DocumentError, match="empty"):
        upload("a.txt", b"")


def test_enforces_size_limit(upload, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_size_mb", 0)
    with pytest.raises(document_service.DocumentError) as e:
        upload("a.txt", b"hello world")
    assert e.value.status_code == 413


def test_filename_is_sanitised(upload):
    doc = upload("../../etc/pass wd?.txt", b"Some real content here.")
    assert "/" not in doc.filename and ".." not in doc.filename
    assert Path(doc.file_path).parent == Path(__import__("os").environ["UPLOAD_DIR"])


# ---- 3. duplicate detection ----------------------------------------------------
def test_duplicate_upload_is_detected(upload, db):
    upload("a.txt", b"Policy text about leave.")
    with pytest.raises(document_service.DuplicateDocument):
        upload("renamed.txt", b"Policy text about leave.")
    assert db.scalar(select(func.count()).select_from(Document)) == 1


# ---- 4. extraction (all formats) -----------------------------------------------
def test_pdf_preserves_page_numbers():
    r = extraction_service.extract("pdf", make_pdf(["Alpha page one", "Beta page two", "Gamma page three"]))
    assert r.page_count == 3
    assert [s.page_number for s in r.segments] == [1, 2, 3]
    assert "Beta" in r.segments[1].text


def test_docx_preserves_heading_hierarchy_and_tables():
    data = make_docx(
        [("H1", "Leave Policy"), ("H2", "Annual Leave"), ("P", "24 days per year.")],
        table=[["Type", "Days"], ["Maternity", "180"]],
    )
    r = extraction_service.extract("docx", data)
    para = next(s for s in r.segments if "24 days" in s.text)
    assert para.section_heading == "Leave Policy > Annual Leave"
    table = next(s for s in r.segments if s.is_table)
    assert "Type: Maternity; Days: 180" in table.text  # header stays with its data


def test_pptx_preserves_slide_numbers_and_titles():
    r = extraction_service.extract("pptx", make_pptx([("Intro", "Hello"), ("Launch", "Date is March 14")]))
    assert [(s.page_number, s.section_heading) for s in r.segments] == [(1, "Intro"), (2, "Launch")]


def test_xlsx_keeps_sheet_names_columns_and_rows():
    data = make_xlsx({"Revenue": [["Region", "Q1"], ["North", 100], ["South", 80]], "Costs": [["Item", "Amt"], ["Rent", 5]]})
    r = extraction_service.extract("xlsx", data)
    assert {s.sheet_name for s in r.sheets} == {"Revenue", "Costs"}
    rev = next(s for s in r.segments if s.metadata["sheet"] == "Revenue")
    assert "Columns: Region | Q1" in rev.text and "Region: North; Q1: 100" in rev.text


def test_csv_and_text_and_markdown():
    csv_r = extraction_service.extract("csv", b"name,amount\nAcme,1200\nBeta,300\n")
    assert csv_r.sheets[0].rows == [["Acme", 1200], ["Beta", 300]]
    md = extraction_service.extract("md", b"# Top\n## Sub\nBody text.\n")
    assert md.segments[0].section_heading == "Top > Sub"
    txt = extraction_service.extract("txt", b"One.\n\nTwo.")
    assert len(txt.segments) == 2


def test_image_only_pdf_is_reported_not_faked():
    with pytest.raises(ExtractionError, match="No extractable text"):
        extraction_service.extract("pdf", make_pdf([""]))


# ---- 5. chunking ----------------------------------------------------------------
def test_chunks_respect_size_and_overlap():
    text_ = " ".join(f"Sentence number {i} talks about policy." for i in range(120))
    chunks = chunking_service.chunk_segments([Segment(text=text_, page_number=4)], 400, 80)
    assert len(chunks) > 3
    assert all(len(c.text) <= 400 + 80 for c in chunks)
    assert all(c.page_number == 4 for c in chunks)


def test_table_chunks_repeat_header_and_never_split_a_row():
    rows = "\n".join(f"Row {i}: Region: R{i}; Value: {i * 10}" for i in range(2, 200))
    text_ = "Sheet: S\nColumns: Region | Value\n" + rows
    chunks = chunking_service.chunk_segments([Segment(text=text_, is_table=True)], 500, 50)
    assert len(chunks) > 1
    for c in chunks:
        assert c.text.startswith("Sheet: S\nColumns: Region | Value")
        for line in c.text.split("\n")[2:]:
            assert line.startswith("Row ") and line.endswith(tuple("0123456789"))


# ---- 6. embedding integration (OpenAI client mocked at the SDK boundary) ----------
def test_embedding_service_batches_and_fails_loudly(monkeypatch):
    calls = []

    class Resp:
        def __init__(self, n):
            self.data = [type("D", (), {"embedding": [0.1] * DIM})() for _ in range(n)]

    class Emb:
        def create(self, model, input, dimensions):
            calls.append(len(input))
            return Resp(len(input))

    class Client:
        embeddings = Emb()

    monkeypatch.undo()  # use the real embed_texts, not the autouse fake
    monkeypatch.setattr(embedding_service, "_client", lambda: Client())
    out = embedding_service.embed_texts(["t"] * 150)
    assert len(out) == 150 and calls == [64, 64, 22]

    class Boom:
        class embeddings:
            @staticmethod
            def create(**kw):
                raise RuntimeError("rate limited")

    monkeypatch.setattr(embedding_service, "_client", lambda: Boom())
    with pytest.raises(embedding_service.EmbeddingError):
        embedding_service.embed_texts(["x"])


def test_failed_embedding_never_reports_success(upload, db, monkeypatch):
    def boom(texts):
        raise embedding_service.EmbeddingError("down")

    monkeypatch.setattr(embedding_service, "embed_texts", boom)
    with pytest.raises(document_service.DocumentError, match="Processing failed"):
        upload("a.txt", b"Content that needs embedding.")
    assert db.scalar(select(func.count()).select_from(Document)) == 0
    assert db.scalar(select(func.count()).select_from(DocumentChunk)) == 0
    assert not list(Path(__import__("os").environ["UPLOAD_DIR"]).glob("*.txt"))
    monkeypatch.undo()


# ---- 7. vector storage -----------------------------------------------------------
def test_chunks_and_vectors_persist_in_pgvector(upload, db):
    doc = upload("a.pdf", make_pdf(["Annual leave is 24 days", "Maternity leave is 20 weeks"]))
    assert doc.status == "processed" and doc.chunk_count == 2 and doc.page_count == 2
    dims = db.execute(text("SELECT DISTINCT vector_dims(embedding) FROM document_chunks")).scalars().all()
    assert dims == [DIM]
    nearest = db.execute(
        text("SELECT page_number FROM document_chunks ORDER BY embedding <=> CAST(:q AS vector) LIMIT 1"),
        {"q": str(__import__("tests.conftest", fromlist=["x"]).fake_vector("maternity leave weeks"))},
    ).scalar()
    assert nearest == 2


def test_spreadsheet_rows_stored_structurally(upload, db):
    upload("fin.csv", b"Region,Revenue\nNorth,100\nSouth,200\n")
    sheet = db.scalars(select(SheetTable)).one()
    assert sheet.columns == ["Region", "Revenue"] and sheet.rows == [["North", 100], ["South", 200]]


# ---- 16. deletion -----------------------------------------------------------------
def test_delete_removes_chunks_sheets_and_file(upload, db):
    doc = upload("fin.csv", b"Region,Revenue\nNorth,100\n")
    path = Path(doc.file_path)
    assert path.exists()
    document_service.delete_document(db, doc.id)
    assert not path.exists()
    for model in (Document, DocumentChunk, SheetTable):
        assert db.scalar(select(func.count()).select_from(model)) == 0


def test_delete_unknown_document_is_404(db):
    import uuid

    with pytest.raises(document_service.DocumentError) as e:
        document_service.delete_document(db, uuid.uuid4())
    assert e.value.status_code == 404
