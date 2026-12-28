import html

import streamlit as st

from components import ui
from services import api

ui.header("Conversation History", "Reopen or remove saved conversations.")


@st.dialog("Delete conversation")
def confirm_delete(conv: dict):
    st.write(f"Delete **{conv['title']}** and all of its messages?")
    c1, c2 = st.columns(2)
    if c1.button("Delete permanently", type="primary", use_container_width=True):
        try:
            api.delete_conversation(conv["id"])
            if st.session_state.get("conversation_id") == conv["id"]:
                st.session_state.conversation_id = None
            st.rerun()
        except api.ApiError as exc:
            st.error(str(exc))
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


try:
    convs = api.list_conversations()
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()

if not convs:
    ui.empty("No saved conversations", "Conversations appear here after you ask a question in the AI Assistant.")

for c in convs:
    with st.container(border=True):
        a, b, d = st.columns([6, 2, 1])
        a.markdown(
            f"**{html.escape(c['title'])}**  \n<span class='kh-row-meta'>Updated {ui.fmt_time(c['updated_at'])}</span>",
            unsafe_allow_html=True,
        )
        if b.button("Open", key=f"open_{c['id']}", use_container_width=True):
            st.session_state.conversation_id = c["id"]
            st.switch_page("pages/assistant.py")
        if d.button("", icon=":material/delete:", key=f"del_{c['id']}", help="Delete conversation"):
            confirm_delete(c)
