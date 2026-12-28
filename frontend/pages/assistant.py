import html

import streamlit as st

from components import ui
from services import api

ui.header("AI Assistant", "Ask questions across your documents. Every answer is cited, or declined if there is no evidence.")

# Session state only remembers which saved conversation is open. All history lives in the database.
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

try:
    collections = api.list_collections()
    convs = api.list_conversations()
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.markdown("---")
    if st.button("New conversation", icon=":material/add:", use_container_width=True, type="primary"):
        st.session_state.conversation_id = None
        st.rerun()
    st.caption("Recent conversations")
    for c in convs[:8]:
        if st.button(c["title"][:32], key=f"open_{c['id']}", use_container_width=True):
            st.session_state.conversation_id = c["id"]
            st.rerun()

with st.expander("Search scope and external research", expanded=False):
    coll_by_id = {c["id"]: c["name"] for c in collections}
    scope = st.multiselect("Limit to collections", options=list(coll_by_id), format_func=lambda i: coll_by_id[i],
                           placeholder="All documents")
    use_external = st.toggle(
        "Use external research for the next question",
        help="Off by default. When on, the next question is sent to an external tool instead of your documents.",
    )
    external_tool, external_url = None, None
    if use_external:
        label = {"web_search": "Web search", "doc_research": "Documentation research", "extract_url": "Webpage extraction"}
        external_tool = st.selectbox("Tool", list(label), format_func=lambda k: label[k])
        if external_tool == "extract_url":
            external_url = st.text_input("Public URL to extract", placeholder="https://")
        st.info("External results come from the internet. They are not your company documents and are labelled accordingly.")


def render_message(m: dict) -> None:
    with st.chat_message(m["role"]):
        if m["role"] == "assistant" and m["source_type"] == "external":
            st.markdown(ui.pill("External research", "ext"), unsafe_allow_html=True)
        st.markdown(m["content"])
        ext = m.get("external_results")
        if ext:
            for r in ext.get("results", []) or ext.get("references", []):
                st.markdown(f"- [{r.get('title') or r['url']}]({r['url']})" + (f"  \n  {r['snippet']}" if r.get("snippet") else ""))
            if ext.get("content"):
                st.caption(f"Extracted from {ext['url']}" + (" (truncated)" if ext.get("truncated") else ""))
                with st.expander("Extracted page content"):
                    st.text(ext["content"][:5000])
        if m.get("abstained"):
            st.caption("No supporting evidence was found in your uploaded documents.")
        for i, s in enumerate(m.get("sources", []), start=1):
            page = s["page_number"] if s["page_number"] is not None else "n/a"
            with st.expander(f"Source {i}: {s['document_name']}  |  Page {page}"):
                meta = f"Section: {s['section_heading'] or 'n/a'}"
                if s["relevance"] is not None:
                    meta += f"  |  Relevance score: {s['relevance']:.2f}"
                st.markdown(f'<div class="kh-citation-meta">{html.escape(meta)}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="kh-source">{html.escape(s["excerpt"])}</div>', unsafe_allow_html=True)
                if s["document_id"]:
                    st.download_button(
                        "Download original document", data=lambda doc_id=s["document_id"]: api.fetch_document_file(doc_id),
                        file_name=s["document_name"], key=f"dl_{m['id']}_{i}",
                    )
                else:
                    st.caption("The original document has since been deleted.")


messages = []
if st.session_state.conversation_id:
    try:
        messages = api.get_conversation(st.session_state.conversation_id)["messages"]
    except api.ApiError as exc:
        st.warning(f"Could not load this conversation: {exc}")
        st.session_state.conversation_id = None

if not messages:
    ui.empty("Start a conversation", "Ask about policies, contracts, reports or spreadsheets you have uploaded.")
for m in messages:
    render_message(m)

question = st.chat_input("Ask a question about your documents")
if question:
    if external_tool == "extract_url" and not external_url:
        st.error("Enter a URL to extract, or turn off external research.")
        st.stop()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching your documents" if not external_tool else "Running external research"):
            try:
                resp = api.chat(
                    {
                        "question": question,
                        "conversation_id": st.session_state.conversation_id,
                        "collection_ids": scope or None,
                        "external_tool": external_tool,
                        "external_url": external_url or None,
                    }
                )
                st.session_state.conversation_id = resp["conversation_id"]
                st.rerun()
            except api.ApiError as exc:
                st.error(f"Could not get an answer: {exc}")
