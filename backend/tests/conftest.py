"""Test fixtures.

Real: PostgreSQL + pgvector, SQLAlchemy models, migrations, extraction, chunking, retrieval, reranking,
citation logic, LangGraph pipeline, FastAPI app, MCP stdio protocol.

Test doubles (the paid/external services only):
* FakeEmbedder  - deterministic bag-of-words hashing vectors standing in for OpenAI embeddings.
* ScriptedLLM   - returns pre-scripted model outputs so the pipeline's *guardrails* can be tested.
  These tests prove the system handles good and bad model output correctly. They do NOT measure
  real answer quality; that is what the evaluation module is for (needs a real OPENAI_API_KEY).
"""
import hashlib
import io
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

TEST_DB = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://knowledgehub:change_me@localhost:5433/knowledgehub_test"
)
os.environ["DATABASE_URL"] = TEST_DB
os.environ["UPLOAD_DIR"] = tempfile.mkdtemp(prefix="kh-test-uploads-")
os.environ["OPENAI_API_KEY"] = "test-key-not-used"
os.environ["EMBEDDING_DIMENSIONS"] = "1536"
os.environ.pop("TAVILY_API_KEY", None)
os.environ.pop("FIRECRAWL_API_KEY", None)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import text  # noqa: E402

from app.agents.state import RagDeps  # noqa: E402
from app.database import SessionLocal, engine  # noqa: E402

DIM = 1536
STOP = {"the", "a", "an", "of", "is", "are", "to", "and", "in", "for", "what", "how", "does", "do", "per"}


def fake_vector(text_: str) -> list[float]:
    vec = [0.0] * DIM
    for tok in re.findall(r"[a-z0-9]+", text_.lower()):
        if tok in STOP:
            continue
        idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM
        vec[idx] += 1.0
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


class ScriptedLLM:
    """Callable standing in for the chat model. `answer` is what the 'model' returns for answer prompts."""

    def __init__(self, answer: dict | None = None, rewrite: str | None = None):
        self.answer = answer or {"sufficient": True, "answer": "Employees get leave. [S1]"}
        self.rewrite = rewrite
        self.calls: list[str] = []

    def __call__(self, messages: list) -> dict:
        system = messages[0].content
        user = messages[-1].content
        if "standalone search query" in system:
            self.calls.append("rewrite")
            return {"query": self.rewrite or user.split("Latest question:")[-1].strip()}
        self.calls.append("answer")
        self.last_prompt = user
        return self.answer


# ---------------------------------------------------------------- database
def _migrate_once():
    env = {**os.environ, "DATABASE_URL": TEST_DB}
    backend = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"], cwd=backend, env=env, capture_output=True, text=True
    )
    if r.returncode != 0:
        pytest.exit(f"Test database migration failed:\n{r.stderr[-800:]}", returncode=2)


@pytest.fixture(scope="session", autouse=True)
def _database():
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
    except Exception as exc:  # no DB -> do not silently pass
        pytest.exit(f"Test database not reachable at {TEST_DB}: {type(exc).__name__}", returncode=2)
    _migrate_once()
    yield


@pytest.fixture(autouse=True)
def clean_db(_database):
    with engine.begin() as c:
        c.execute(
            text(
                "TRUNCATE message_sources, messages, conversations, sheet_tables, document_chunks, "
                "documents, collections, auth_sessions, users RESTART IDENTITY CASCADE"
            )
        )
    from app.services import auth_service

    auth_service.reset_throttle()
    for f in Path(os.environ["UPLOAD_DIR"]).glob("*"):  # files are not covered by TRUNCATE
        f.unlink()
    yield


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    from app.services import embedding_service

    monkeypatch.setattr(embedding_service, "embed_texts", lambda texts: [fake_vector(t) for t in texts])
    monkeypatch.setattr(embedding_service, "embed_query", lambda t: fake_vector(t))


@pytest.fixture
def make_deps(db):
    def _make(llm=None, external=None, **kw) -> RagDeps:
        return RagDeps(
            db=db,
            embed_query=fake_vector,
            llm_json=llm or ScriptedLLM(),
            call_external=external or (lambda tool, args: (_ for _ in ()).throw(AssertionError("external tool called"))),
            top_k=kw.get("top_k", 6),
            candidate_k=kw.get("candidate_k", 30),
            similarity_threshold=kw.get("similarity_threshold", 0.05),
            rerank_threshold=kw.get("rerank_threshold", 0.15),
        )

    return _make


# ---------------------------------------------------------------- file builders
def make_pdf(pages: list[str]) -> bytes:
    """Minimal valid multi-page PDF with extractable text."""
    objs: list[bytes] = []
    n = len(pages)
    font_id = 3 + 2 * n
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    for i, t in enumerate(pages):
        page_id, content_id = 3 + 2 * i, 4 + 2 * i
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        safe = t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode()
        objs.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    return out.getvalue()


def make_docx(paragraphs: list[tuple[str, str]], table: list[list[str]] | None = None) -> bytes:
    from docx import Document

    d = Document()
    for style, text_ in paragraphs:
        if style.startswith("H"):
            d.add_heading(text_, int(style[1]))
        else:
            d.add_paragraph(text_)
    if table:
        t = d.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, val in enumerate(row):
                t.rows[r].cells[c].text = val
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def make_pptx(slides: list[tuple[str, str]]) -> bytes:
    from pptx import Presentation

    p = Presentation()
    for title, body in slides:
        s = p.slides.add_slide(p.slide_layouts[1])
        s.shapes.title.text = title
        s.placeholders[1].text = body
    buf = io.BytesIO()
    p.save(buf)
    return buf.getvalue()


def make_xlsx(sheets: dict[str, list[list]]) -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for r in rows:
            ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


@pytest.fixture
def upload(db):
    from app.services import document_service

    def _upload(name: str, data: bytes, collection_id=None):
        return document_service.upload_document(db, name, data, collection_id)

    return _upload


@pytest.fixture
def client(monkeypatch, make_deps):
    from fastapi.testclient import TestClient

    from app.main import app

    return TestClient(app)


def signed_in_client(email="user@example.com", password="correct horse"):
    """A TestClient already registered and carrying its bearer token."""
    from fastapi.testclient import TestClient

    from app.main import app

    c = TestClient(app)
    r = c.post("/api/auth/register", json={"email": email, "password": password, "display_name": "Test"})
    assert r.status_code == 201, r.text
    c.headers["Authorization"] = f"Bearer {r.json()['token']}"
    c.user_id = r.json()["user"]["id"]
    return c


def uid() -> str:
    return str(uuid.uuid4())
