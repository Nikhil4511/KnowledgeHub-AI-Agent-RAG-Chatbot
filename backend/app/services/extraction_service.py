"""Format-specific text extraction that preserves pages, headings, tables and sheets."""
import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_TYPES = {"pdf", "docx", "txt", "md", "csv", "xlsx", "pptx"}

# Magic-byte signatures used to verify actual content against the claimed extension.
ZIP_MAGIC = b"PK\x03\x04"
PDF_MAGIC = b"%PDF"


class ExtractionError(Exception):
    pass


@dataclass
class Segment:
    """A unit of extracted content with its source metadata."""

    text: str
    page_number: int | None = None
    section_heading: str | None = None
    is_table: bool = False
    metadata: dict = field(default_factory=dict)


@dataclass
class SheetData:
    sheet_name: str
    columns: list[str]
    rows: list[list]


@dataclass
class ExtractionResult:
    segments: list[Segment]
    page_count: int | None = None
    sheets: list[SheetData] = field(default_factory=list)


def validate_content(file_type: str, data: bytes) -> None:
    """Raise ExtractionError if the bytes do not match the claimed type."""
    if file_type not in SUPPORTED_TYPES:
        raise ExtractionError(f"Unsupported file type: .{file_type}")
    if not data:
        raise ExtractionError("The file is empty.")
    if file_type == "pdf" and not data.startswith(PDF_MAGIC):
        raise ExtractionError("File content is not a valid PDF.")
    if file_type in {"docx", "xlsx", "pptx"}:
        if not data.startswith(ZIP_MAGIC):
            raise ExtractionError(f"File content is not a valid {file_type.upper()} file.")
        marker = {"docx": b"word/", "xlsx": b"xl/", "pptx": b"ppt/"}[file_type]
        if marker not in data[: 2 * 1024 * 1024] and marker not in data:
            raise ExtractionError(f"File content is not a valid {file_type.upper()} file.")
    if file_type in {"txt", "md", "csv"}:
        if b"\x00" in data[:4096]:
            raise ExtractionError("File appears to be binary, not text.")


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ExtractionError("Could not decode text file.")


def _extract_pdf(data: bytes) -> ExtractionResult:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ExtractionError("Encrypted PDFs are not supported.")
        segments = []
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                segments.append(Segment(text=text, page_number=i))
        return ExtractionResult(segments=segments, page_count=len(reader.pages))
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"Could not read PDF: {exc}") from exc


def _table_to_text(rows: list[list[str]]) -> str:
    """Render a table keeping the header row with every data row (header stays with its data)."""
    if not rows:
        return ""
    header = [c.strip() for c in rows[0]]
    lines = []
    for r in rows[1:]:
        pairs = [f"{h}: {c.strip()}" for h, c in zip(header, r) if c.strip()]
        if pairs:
            lines.append("; ".join(pairs))
    if not lines:
        return " | ".join(header)
    return "Table columns: " + " | ".join(header) + "\n" + "\n".join(lines)


def _extract_docx(data: bytes) -> ExtractionResult:
    from docx import Document as DocxDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = DocxDocument(io.BytesIO(data))
    except Exception as exc:
        raise ExtractionError(f"Could not read DOCX: {exc}") from exc

    segments: list[Segment] = []
    heading_stack: list[str] = []
    buffer: list[str] = []

    def flush():
        if buffer:
            segments.append(
                Segment(text="\n".join(buffer), section_heading=" > ".join(heading_stack) or None)
            )
            buffer.clear()

    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "") if para.style is not None else ""
            m = re.match(r"Heading (\d)", style)
            if m or style == "Title":
                flush()
                level = int(m.group(1)) if m else 1
                heading_stack[:] = heading_stack[: level - 1] + [text]
            else:
                buffer.append(text)
        elif tag == "tbl":
            flush()
            table = Table(child, doc)
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            text = _table_to_text(rows)
            if text:
                segments.append(
                    Segment(text=text, section_heading=" > ".join(heading_stack) or None, is_table=True)
                )
    flush()
    return ExtractionResult(segments=segments)


def _extract_pptx(data: bytes) -> ExtractionResult:
    from pptx import Presentation

    try:
        prs = Presentation(io.BytesIO(data))
    except Exception as exc:
        raise ExtractionError(f"Could not read PPTX: {exc}") from exc

    segments = []
    for i, slide in enumerate(prs.slides, start=1):
        title = None
        if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
            title = slide.shapes.title.text_frame.text.strip() or None
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                t = shape.text_frame.text.strip()
                if t and t != title:
                    parts.append(t)
            if getattr(shape, "has_table", False) and shape.has_table:
                rows = [[c.text for c in r.cells] for r in shape.table.rows]
                parts.append(_table_to_text(rows))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append("Speaker notes: " + notes)
        text = "\n".join(parts).strip()
        if title or text:
            segments.append(
                Segment(text=(text or title or ""), page_number=i, section_heading=title)
            )
    return ExtractionResult(segments=segments, page_count=len(prs.slides))


def _rows_to_sheet_segments(sheet_name: str, header: list[str], rows: list[list], batch: int = 20):
    """Chunk rows in batches; every batch repeats the column header so context is never lost."""
    segments = []
    for start in range(0, len(rows), batch):
        group = rows[start : start + batch]
        lines = []
        for offset, r in enumerate(group):
            pairs = [f"{h}: {v}" for h, v in zip(header, r) if v not in (None, "")]
            if pairs:
                lines.append(f"Row {start + offset + 2}: " + "; ".join(pairs))
        if lines:
            text = f"Sheet: {sheet_name}\nColumns: {' | '.join(header)}\n" + "\n".join(lines)
            segments.append(
                Segment(
                    text=text,
                    section_heading=f"Sheet: {sheet_name}",
                    is_table=True,
                    metadata={"sheet": sheet_name, "row_start": start + 2, "row_end": start + len(group) + 1},
                )
            )
    return segments


def _clean_header(raw: list) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for i, h in enumerate(raw):
        name = str(h).strip() if h not in (None, "") else f"Column {i + 1}"
        seen[name] = seen.get(name, 0) + 1
        out.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return out


def _extract_xlsx(data: bytes) -> ExtractionResult:
    from openpyxl import load_workbook

    try:
        wb = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
    except Exception as exc:
        raise ExtractionError(f"Could not read XLSX: {exc}") from exc

    segments, sheets = [], []
    for ws in wb.worksheets:
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(c not in (None, "") for c in r)]
        if not rows:
            continue
        header = _clean_header(rows[0])
        body = [[("" if c is None else c) for c in r] for r in rows[1:]]
        sheets.append(
            SheetData(
                sheet_name=ws.title,
                columns=header,
                rows=[[c if isinstance(c, (int, float, str, bool)) else str(c) for c in r] for r in body],
            )
        )
        segments.extend(_rows_to_sheet_segments(ws.title, header, body))
    return ExtractionResult(segments=segments, page_count=len(wb.worksheets), sheets=sheets)


def _extract_csv(data: bytes) -> ExtractionResult:
    text = _decode(data)
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = [r for r in csv.reader(io.StringIO(text), dialect) if any(c.strip() for c in r)]
    if not rows:
        raise ExtractionError("CSV file has no rows.")
    header = _clean_header(rows[0])
    body = rows[1:]

    def num(v: str):
        try:
            f = float(v.replace(",", ""))
            return int(f) if f.is_integer() and "." not in v else f
        except ValueError:
            return v

    typed = [[num(c) for c in r] for r in body]
    sheet = SheetData(sheet_name="CSV", columns=header, rows=typed)
    return ExtractionResult(
        segments=_rows_to_sheet_segments("CSV", header, body), sheets=[sheet], page_count=1
    )


def _extract_text(data: bytes, markdown: bool) -> ExtractionResult:
    text = _decode(data)
    if not markdown:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        return ExtractionResult(segments=[Segment(text=p) for p in paras])
    segments, heading_stack, buffer = [], [], []

    def flush():
        if buffer:
            body = "\n".join(buffer).strip()
            if body:
                segments.append(Segment(text=body, section_heading=" > ".join(heading_stack) or None))
            buffer.clear()

    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            level = len(m.group(1))
            heading_stack[:] = heading_stack[: level - 1] + [m.group(2).strip()]
        else:
            buffer.append(line)
    flush()
    return ExtractionResult(segments=segments)


def extract(file_type: str, data: bytes) -> ExtractionResult:
    validate_content(file_type, data)
    handlers = {
        "pdf": _extract_pdf,
        "docx": _extract_docx,
        "pptx": _extract_pptx,
        "xlsx": _extract_xlsx,
        "csv": _extract_csv,
        "txt": lambda d: _extract_text(d, False),
        "md": lambda d: _extract_text(d, True),
    }
    result = handlers[file_type](data)
    if not result.segments:
        raise ExtractionError(
            "No extractable text found. Scanned or image-only documents are not supported (no OCR)."
        )
    return result


def file_type_from_name(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".")
