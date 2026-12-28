import html

import plotly.graph_objects as go
import streamlit as st

from components import ui
from services import api

ui.header("Dashboard", "Overview of your knowledge base and recent activity.")

try:
    s = api.stats()
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()

cols = st.columns(4)
with cols[0]:
    ui.metric("Total documents", s["total_documents"], f"{s['total_chunks']} searchable chunks")
with cols[1]:
    ui.metric("Processed", s["processed_documents"], "Ready for questions")
with cols[2]:
    ui.metric("Processing", s["processing_documents"], f"{s['failed_documents']} failed" if s["failed_documents"] else "In progress")
with cols[3]:
    ui.metric("Conversations", s["total_conversations"], "Saved in history")

left, right = st.columns([3, 2])
with left:
    ui.section("Recent uploads")
    if s["recent_documents"]:
        rows = "".join(
            ui.row(
                html.escape(d["filename"]),
                ui.status_pill(d["status"]),
                f"{d['file_type'].upper()}  |  {ui.human_size(d['file_size'])}  |  {ui.fmt_time(d['created_at'])}",
            )
            for d in s["recent_documents"]
        )
        st.markdown(f'<div class="kh-card">{rows}</div>', unsafe_allow_html=True)
    else:
        ui.empty("No documents yet", "Upload your first document from the Documents page.")

    ui.section("Recent activity")
    if s["recent_conversations"]:
        rows = "".join(
            ui.row(html.escape(c["title"]), "", f"Updated {ui.fmt_time(c['updated_at'])}")
            for c in s["recent_conversations"]
        )
        st.markdown(f'<div class="kh-card">{rows}</div>', unsafe_allow_html=True)
    else:
        ui.empty("No conversations yet", "Ask a question in the AI Assistant to get started.")

with right:
    ui.section("Storage overview")
    st.markdown(
        f'<div class="kh-card"><div class="kh-metric-label">Original files stored</div>'
        f'<div class="kh-metric-value">{ui.human_size(s["storage_bytes"])}</div></div>',
        unsafe_allow_html=True,
    )
    if s["by_type"]:
        types = sorted(s["by_type"].items(), key=lambda kv: -kv[1])
        fig = go.Figure(
            go.Bar(x=[t.upper() for t, _ in types], y=[n for _, n in types], marker_color="#4f7df0")
        )
        fig.update_layout(
            height=260, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(dtick=1, gridcolor="rgba(128,128,128,0.25)"), xaxis=dict(title=None), title=None,
        )
        st.markdown('<div class="kh-section">Documents by type</div>', unsafe_allow_html=True)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
