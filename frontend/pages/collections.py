import html

import streamlit as st

from components import ui
from services import api

ui.header("Collections", "Group documents by team or topic and restrict searches to a collection.")

with st.form("new_collection", clear_on_submit=True):
    c1, c2 = st.columns([2, 3])
    name = c1.text_input("Name", max_chars=100)
    desc = c2.text_input("Description (optional)", max_chars=500)
    if st.form_submit_button("Create collection", type="primary"):
        if not name.strip():
            st.error("Enter a collection name.")
        else:
            try:
                api.create_collection(name.strip(), desc.strip())
                st.success(f"Collection '{name.strip()}' created.")
            except api.ApiError as exc:
                st.error(str(exc))

try:
    collections = api.list_collections()
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()

ui.section("All collections")
if not collections:
    ui.empty("No collections", "Create a collection above to start organising documents.")
else:
    rows = "".join(
        ui.row(
            f"<strong>{html.escape(c['name'])}</strong>",
            ui.pill(f"{c['document_count']} document{'s' if c['document_count'] != 1 else ''}", "info"),
            c["description"] or "",
        )
        for c in collections
    )
    st.markdown(f'<div class="kh-card">{rows}</div>', unsafe_allow_html=True)
st.caption("Assign documents to collections on the Documents page. Select collections in the AI Assistant to filter retrieval.")
