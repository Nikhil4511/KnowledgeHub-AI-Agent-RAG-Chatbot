"""RAG evaluation: runs a labelled question set through the real pipeline and reports metrics.

Usage (requires OPENAI_API_KEY and a migrated database):
    python -m app.services.evaluation_service

Metric notes (honest limitations):
* retrieval precision / recall are measured against expected *documents* (and page when given).
* context relevance = share of context chunks containing an expected evidence keyword.
* faithfulness is a deterministic PROXY: every number in the answer must appear in a cited chunk
  (or in computed spreadsheet evidence). It does not detect every unsupported paraphrase.
* answer relevance = expected facts present in the answer text.
These measure a small dataset; they are not a guarantee of production accuracy.
"""
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[3] / "evaluations" / "dataset"
RESULTS_DIR = Path(__file__).resolve().parents[3] / "evaluations" / "results"

NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass
class QuestionResult:
    id: str
    category: str
    abstained: bool
    should_abstain: bool
    abstention_correct: bool
    retrieval_precision: float | None = None
    retrieval_recall: float | None = None
    context_relevance: float | None = None
    faithfulness: float | None = None
    answer_relevance: float | None = None
    citation_correct: float | None = None
    answer: str = ""
    notes: list[str] = field(default_factory=list)


def _norm_num(s: str) -> str:
    return s.replace(",", "").rstrip(".")


def retrieval_metrics(context_docs: list[str], expected_docs: list[str]) -> tuple[float | None, float | None]:
    if not expected_docs:
        return None, None
    if not context_docs:
        return 0.0, 0.0
    hit = [d for d in context_docs if d in expected_docs]
    precision = len(hit) / len(context_docs)
    recall = len(set(hit)) / len(set(expected_docs))
    return precision, recall


def context_relevance(chunk_texts: list[str], keywords: list[str]) -> float | None:
    if not keywords or not chunk_texts:
        return None
    ok = sum(1 for t in chunk_texts if any(k.lower() in t.lower() for k in keywords))
    return ok / len(chunk_texts)


def answer_relevance(answer: str, must_contain: list[str], mode: str) -> float | None:
    if not must_contain:
        return None
    found = [m for m in must_contain if m.lower() in answer.lower()]
    if mode == "any":
        return 1.0 if found else 0.0
    return len(found) / len(must_contain)


def faithfulness_proxy(answer: str, evidence_texts: list[str]) -> float | None:
    """Fraction of numbers in the answer that occur in the cited evidence."""
    body = re.sub(r"\[[^\]]*\|[^\]]*\|[^\]]*\]", "", answer)  # remove rendered citations
    numbers = {_norm_num(n) for n in NUM_RE.findall(body)}
    if not numbers:
        return None
    evidence = _norm_num(" ".join(evidence_texts).replace(",", ""))
    return sum(1 for n in numbers if n in evidence) / len(numbers)


def citation_correctness(
    cited: list[tuple[str, int | None]], expected_docs: list[str], expected_page: int | None
) -> float | None:
    if not expected_docs:
        return None
    if not cited:
        return 0.0
    good = 0
    for doc, page in cited:
        if doc in expected_docs and (expected_page is None or page == expected_page):
            good += 1
    return good / len(cited)


def summarize(results: list[QuestionResult]) -> dict:
    def mean(attr):
        vals = [getattr(r, attr) for r in results if getattr(r, attr) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    return {
        "questions": len(results),
        "retrieval_precision": mean("retrieval_precision"),
        "retrieval_recall": mean("retrieval_recall"),
        "context_relevance": mean("context_relevance"),
        "faithfulness_proxy": mean("faithfulness"),
        "answer_relevance": mean("answer_relevance"),
        "citation_correctness": mean("citation_correct"),
        "abstention_correctness": round(
            sum(1 for r in results if r.abstention_correct) / len(results), 3
        )
        if results
        else None,
    }


def _build_pptx(path: Path) -> None:
    from pptx import Presentation

    prs = Presentation()
    for title, body in [("Roadmap Overview", "Two phases planned."), ("Launch Plan", "The product launch date is March 14.")]:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
    prs.save(path)


def run(db, deps) -> dict:
    """Ingest the corpus into the connected database, run all questions, write a results file."""
    import tempfile

    from app.agents.graph import build_graph
    from app.models import Document
    from app.services import document_service

    questions = json.loads((DATASET_DIR / "questions.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        _build_pptx(Path(tmp) / "roadmap.pptx")
        files = list((DATASET_DIR / "corpus").iterdir()) + [Path(tmp) / "roadmap.pptx"]
        for f in files:
            try:
                document_service.upload_document(db, f.name, f.read_bytes())
            except document_service.DuplicateDocument:
                pass

    graph = build_graph(deps)
    results: list[QuestionResult] = []
    for q in questions:
        history = []
        for h in q.get("history", []):
            history.append({"role": "user", "content": h})
        state = graph.invoke(
            {"question": q["question"], "history": history, "external_tool": None, "trace": []}
        )
        ctx = state.get("context", [])
        cited = state.get("citations", [])
        abstained = bool(state.get("abstained"))
        res = QuestionResult(
            id=q["id"],
            category=q["category"],
            abstained=abstained,
            should_abstain=q["should_abstain"],
            abstention_correct=(abstained == q["should_abstain"]),
            answer=state.get("answer", ""),
        )
        if not q["should_abstain"]:
            res.retrieval_precision, res.retrieval_recall = retrieval_metrics(
                [c.document_name for c in ctx], q["expected_documents"]
            )
            res.context_relevance = context_relevance([c.text for c in ctx], q["evidence_keywords"])
            evidence = [c.text + " " + " ".join(c.notes) for c in cited]
            res.faithfulness = faithfulness_proxy(res.answer, evidence) if not abstained else None
            res.answer_relevance = (
                0.0 if abstained else answer_relevance(res.answer, q["must_contain"], q["match"])
            )
            res.citation_correct = citation_correctness(
                [(c.document_name, c.page_number) for c in cited],
                q["expected_documents"],
                q.get("expected_page"),
            )
        results.append(res)

    report = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "summary": summarize(results),
        "results": [asdict(r) for r in results],
        "limitations": [
            "Small hand-written dataset; scores are indicative, not a production accuracy claim.",
            "Faithfulness is a numeric-support proxy, not a full entailment check.",
            "Results depend on the configured OpenAI models and thresholds.",
        ],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"eval_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    from app.database import SessionLocal
    from app.services.chat_service import default_deps

    with SessionLocal() as session:
        rep = run(session, default_deps(session))
    print(json.dumps(rep["summary"], indent=2))
    sys.exit(0)
