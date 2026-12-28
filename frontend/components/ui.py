"""Presentation helpers only (HTML/CSS). No business logic."""
import html
from datetime import datetime
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).resolve().parents[1] / "styles" / "theme.css"

STATUS_PILL = {"processed": "ok", "processing": "warn", "failed": "bad"}


def esc(text) -> str:
    return html.escape(str(text))


def load_css() -> None:
    st.markdown(f"<style>{CSS_PATH.read_text()}</style>", unsafe_allow_html=True)


def brand() -> None:
    st.sidebar.markdown(
        '<div class="kh-brand"><div class="kh-brand-mark">KH</div>'
        '<div><div class="kh-brand-name">KnowledgeHub AI</div>'
        '<div class="kh-brand-sub">Document intelligence</div></div></div>',
        unsafe_allow_html=True,
    )


def header(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="kh-title">{html.escape(title)}</div><div class="kh-subtitle">{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    st.markdown(f'<div class="kh-section">{html.escape(title)}</div>', unsafe_allow_html=True)


def metric(label: str, value, note: str = "") -> None:
    st.markdown(
        f'<div class="kh-card"><div class="kh-metric-label">{html.escape(label)}</div>'
        f'<div class="kh-metric-value">{html.escape(str(value))}</div>'
        f'<div class="kh-metric-note">{html.escape(note)}</div></div>',
        unsafe_allow_html=True,
    )


def pill(text: str, kind: str = "info") -> str:
    return f'<span class="kh-pill kh-pill-{kind}">{html.escape(text)}</span>'


def status_pill(status: str) -> str:
    return pill(status.capitalize(), STATUS_PILL.get(status, "info"))


def empty(title: str, body: str) -> None:
    st.markdown(
        f'<div class="kh-empty"><strong>{html.escape(title)}</strong>{html.escape(body)}</div>',
        unsafe_allow_html=True,
    )


def row(left_html: str, right_html: str = "", meta: str = "") -> str:
    meta_html = f'<div class="kh-row-meta">{html.escape(meta)}</div>' if meta else ""
    return f'<div class="kh-row"><div>{left_html}{meta_html}</div><div>{right_html}</div></div>'


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def fmt_time(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).strftime("%d %b %Y, %H:%M")
    except ValueError:
        return iso
