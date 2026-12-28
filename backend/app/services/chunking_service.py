"""Structure-aware chunking. Table segments are never split mid-row and keep their header."""
import re
from dataclasses import dataclass, field

from app.services.extraction_service import Segment


@dataclass
class Chunk:
    text: str
    page_number: int | None
    section_heading: str | None
    metadata: dict = field(default_factory=dict)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    pieces, current = [], ""
    for sent in _split_sentences(text):
        while len(sent) > size:  # hard-split very long sentences
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sent[:size])
            sent = sent[size - overlap :]
        if current and len(current) + len(sent) + 1 > size:
            pieces.append(current)
            tail = current[-overlap:] if overlap else ""
            # start the next chunk at a word boundary
            tail = tail[tail.find(" ") + 1 :] if " " in tail else ""
            current = (tail + " " + sent).strip()
        else:
            current = (current + " " + sent).strip() if current else sent
    if current:
        pieces.append(current)
    return pieces


def _split_table(text: str, size: int) -> list[str]:
    """Split a table text on row boundaries, repeating header lines in every piece."""
    if len(text) <= size:
        return [text]
    lines = text.split("\n")
    header_lines = [l for l in lines[:2] if l.startswith(("Table columns:", "Sheet:", "Columns:"))]
    body = lines[len(header_lines) :]
    header = "\n".join(header_lines)
    pieces, current = [], []
    for line in body:
        candidate = "\n".join([header, *current, line]) if header else "\n".join([*current, line])
        if current and len(candidate) > size:
            pieces.append("\n".join([header, *current]) if header else "\n".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        pieces.append("\n".join([header, *current]) if header else "\n".join(current))
    return pieces


def chunk_segments(segments: list[Segment], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for seg in segments:
        pieces = _split_table(seg.text, size * 2) if seg.is_table else _split_text(seg.text, size, overlap)
        for p in pieces:
            if p.strip():
                chunks.append(
                    Chunk(
                        text=p,
                        page_number=seg.page_number,
                        section_heading=seg.section_heading,
                        metadata={**seg.metadata, "is_table": seg.is_table},
                    )
                )
    return chunks
