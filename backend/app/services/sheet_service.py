"""Deterministic numeric answers from real spreadsheet cell values (never LLM arithmetic).

Given a question, find spreadsheet columns the question names, detect an aggregate intent
(total / average / max / min / count) and compute it in Python over the stored rows.
The result is attached to a retrieved chunk as evidence so it is cited like any other source.
"""
import re
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Document, SheetTable

OPS = {
    "sum": ("total", "sum", "overall", "combined", "add up"),
    "avg": ("average", "mean", "avg"),
    "max": ("highest", "maximum", "max", "largest", "biggest", "most", "top"),
    "min": ("lowest", "minimum", "min", "smallest", "least"),
    "count": ("how many", "count", "number of"),
}


@dataclass
class SheetEvidence:
    document_id: uuid.UUID
    sheet_name: str
    text: str


def detect_ops(question: str) -> list[str]:
    q = question.lower()
    return [op for op, words in OPS.items() if any(re.search(rf"\b{re.escape(w)}\b", q) for w in words)]


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.replace(",", "").replace("$", "").strip())
        except ValueError:
            return None
    return None


def _fmt(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") if not float(x).is_integer() else f"{int(x):,}"


def compute_evidence(
    db: Session, question: str, document_ids: list[uuid.UUID] | None = None
) -> list[SheetEvidence]:
    ops = detect_ops(question)
    if not ops:
        return []
    q = question.lower()
    stmt = select(SheetTable).join(Document, Document.id == SheetTable.document_id).where(
        Document.status == "processed"
    )
    if document_ids:
        stmt = stmt.where(SheetTable.document_id.in_(document_ids))

    results: list[SheetEvidence] = []
    for sheet in db.scalars(stmt):
        cols = sheet.columns
        named = [i for i, c in enumerate(cols) if str(c).lower() in q]
        for ci in named:
            values = [_num(r[ci]) for r in sheet.rows if ci < len(r)]
            nums = [v for v in values if v is not None]
            if not nums:
                continue
            col = cols[ci]
            lines = []
            for op in ops:
                if op == "sum":
                    lines.append(f"Sum of '{col}' = {_fmt(sum(nums))}")
                elif op == "avg":
                    lines.append(f"Average of '{col}' = {_fmt(sum(nums) / len(nums))}")
                elif op == "max":
                    lines.append(f"Maximum of '{col}' = {_fmt(max(nums))}")
                elif op == "min":
                    lines.append(f"Minimum of '{col}' = {_fmt(min(nums))}")
                elif op == "count":
                    lines.append(f"Count of numeric values in '{col}' = {len(nums)}")
            if lines:
                text = (
                    f"Computed from actual cell values in sheet '{sheet.sheet_name}' "
                    f"({len(nums)} numeric rows): " + "; ".join(lines)
                )
                results.append(SheetEvidence(sheet.document_id, sheet.sheet_name, text))
    return results
