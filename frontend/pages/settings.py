import streamlit as st

from components import ui
from services import api

ui.header("Settings", "Service status and configuration. Secrets are set in the server environment and are never shown here.")

try:
    h = api.health()
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()


def status_row(label: str, ok: bool, ok_text="Configured", bad_text="Not configured") -> str:
    return ui.row(label, ui.pill(ok_text if ok else bad_text, "ok" if ok else "warn"))


rows = (
    status_row("Backend service", h["status"] == "ok", "Healthy", "Degraded")
    + status_row("Database", h["database"], "Connected", "Unavailable")
    + status_row("OpenAI (answers and embeddings)", h["openai_configured"])
)
ui.section("Core services")
st.markdown(f'<div class="kh-card">{rows}</div>', unsafe_allow_html=True)
if not h["openai_configured"]:
    st.warning("OPENAI_API_KEY is not set. Uploading and asking questions require it.")

tools = h["external_tools"]
rows = (
    status_row("Web search (Tavily)", tools["web_search"])
    + status_row("Documentation research (Tavily)", tools["doc_research"])
    + status_row("Webpage extraction (Firecrawl)", tools["extract_url"])
)
ui.section("Optional external research tools")
st.markdown(f'<div class="kh-card">{rows}</div>', unsafe_allow_html=True)
st.caption("Document search works without these. Set TAVILY_API_KEY and FIRECRAWL_API_KEY in .env and restart the backend to enable them.")
