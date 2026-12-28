import html

import streamlit as st

from components import ui
from services import api

SUPPORTED = ["pdf", "docx", "txt", "md", "csv", "xlsx", "pptx"]

ui.header("Documents", "Upload, organise and manage the documents your team can search.")

try:
    collections = api.list_collections()
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()
coll_by_id = {c["id"]: c["name"] for c in collections}


@st.dialog("Delete document")
def confirm_delete(doc: dict):
    st.write(f"Delete **{doc['filename']}**? Its text, embeddings and stored file will be permanently removed.")
    st.caption("Past conversations keep their saved answers, but source links to this document will stop working.")
    c1, c2 = st.columns(2)
    if c1.button("Delete permanently", type="primary", use_container_width=True):
        try:
            api.delete_document(doc["id"])
            st.rerun()
        except api.ApiError as exc:
            st.error(str(exc))
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


with st.container(border=True):
    st.markdown("**Upload documents**")
    st.caption("Supported formats: " + ", ".join(f".{e}" for e in SUPPORTED) + ". Duplicate files are detected automatically.")
    target = st.selectbox(
        "Collection", options=[None, *coll_by_id], format_func=lambda i: "No collection" if i is None else coll_by_id[i]
    )
    files = st.file_uploader("Drag and drop files here", type=SUPPORTED, accept_multiple_files=True, label_visibility="collapsed")
    if files and st.button("Process files", type="primary"):
        progress = st.progress(0.0, text="Starting")
        for i, f in enumerate(files, start=1):
            progress.progress((i - 1) / len(files), text=f"Processing {f.name} ({i} of {len(files)})")
            try:
                doc = api.upload_document(f.name, f.getvalue(), target)
                st.success(f"{doc['filename']}: processed into {doc['chunk_count']} searchable chunks.")
            except api.ApiError as exc:
                if exc.status == 409:
                    st.warning(f"{f.name}: {exc}")
                else:
                    st.error(f"{f.name}: {exc}")
        progress.progress(1.0, text="Finished")

ui.section("Library")
f1, f2, f3 = st.columns([3, 2, 2])
search = f1.text_input("Search by filename", placeholder="Search documents", label_visibility="collapsed")
status = f2.selectbox("Status", ["All statuses", "processed", "processing", "failed"], label_visibility="collapsed")
coll_filter = f3.selectbox(
    "Collection filter", options=[None, *coll_by_id], format_func=lambda i: "All collections" if i is None else coll_by_id[i],
    label_visibility="collapsed",
)

try:
    docs = api.list_documents(search or None, None if status == "All statuses" else status, coll_filter)
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()

if not docs:
    ui.empty("No documents found", "Upload a file above, or adjust your search and filters.")

for d in docs:
    with st.container(border=True):
        a, b, c, e = st.columns([5, 2, 3, 1])
        a.markdown(
            f"**{html.escape(d['filename'])}**  \n<span class='kh-row-meta'>{d['file_type'].upper()} | "
            f"{ui.human_size(d['file_size'])} | {ui.fmt_time(d['created_at'])}</span>",
            unsafe_allow_html=True,
        )
        b.markdown(ui.status_pill(d["status"]), unsafe_allow_html=True)
        options = [None, *coll_by_id]
        current = d["collection_id"] if d["collection_id"] in coll_by_id else None
        chosen = c.selectbox(
            "Collection", options, index=options.index(current), key=f"coll_{d['id']}",
            format_func=lambda i: "No collection" if i is None else coll_by_id[i], label_visibility="collapsed",
        )
        if chosen != current:
            try:
                api.set_document_collection(d["id"], chosen)
                st.rerun()
            except api.ApiError as exc:
                st.error(str(exc))
        if e.button("", icon=":material/delete:", key=f"del_{d['id']}", help="Delete document"):
            confirm_delete(d)
        with st.expander("Details"):
            st.write(
                {
                    "Document ID": d["id"],
                    "SHA-256": d["file_hash"],
                    "Pages / sheets / slides": d["page_count"],
                    "Chunks": d["chunk_count"],
                    "Status detail": d["error_message"] or "None",
                }
            )
            st.download_button(
                "Download original file", data=lambda doc_id=d["id"]: api.fetch_document_file(doc_id),
                file_name=d["filename"], key=f"dl_{d['id']}",
            )
