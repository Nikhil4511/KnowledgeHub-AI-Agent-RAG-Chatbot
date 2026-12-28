"""Citation mapping and validation.

The LLM only emits opaque markers like [S1]. This service maps markers to real retrieved chunks and
renders the display form [Document Name | Page | Section] from stored metadata, so a citation can
never contain a document name or page number the model invented.
"""
import re
from dataclasses import dataclass

from app.services.retrieval_service import Candidate

MARKER_RE = re.compile(r"\[(?:S|s)(\d+)\]")
# Anything that looks like a hand-written citation the model made up instead of using markers.
FORGED_RE = re.compile(r"\[[^\[\]\n]{1,200}\|[^\[\]\n]{1,100}\|[^\[\]\n]{0,200}\]")


@dataclass
class CitationResult:
    text: str
    used: list[int]  # 1-based indices into the context list, in order of first appearance
    valid: bool
    problems: list[str]


def format_citation(c: Candidate) -> str:
    page = str(c.page_number) if c.page_number is not None else "n/a"
    section = c.section_heading or "n/a"
    return f"[{c.document_name} | {page} | {section}]"


def build_label(index: int) -> str:
    return f"S{index}"


def validate_and_render(answer: str, context: list[Candidate]) -> CitationResult:
    problems: list[str] = []
    used: list[int] = []

    def replace(m: re.Match) -> str:
        idx = int(m.group(1))
        if 1 <= idx <= len(context):
            if idx not in used:
                used.append(idx)
            return format_citation(context[idx - 1])
        problems.append(f"unknown source marker S{idx}")
        return ""  # an invalid marker is removed, never shown

    # Forged hand-written citations are stripped before markers are rendered.
    stripped = FORGED_RE.sub("", answer)
    if stripped != answer:
        problems.append("model produced hand-written citation")
    rendered = MARKER_RE.sub(replace, stripped)
    rendered = re.sub(r"[ \t]+([.,;:])", r"\1", rendered)
    rendered = re.sub(r"[ \t]{2,}", " ", rendered).strip()

    if not used:
        problems.append("no valid citations in answer")
    return CitationResult(text=rendered, used=used, valid=bool(used) and not any(
        p.startswith("unknown") for p in problems
    ), problems=problems)
