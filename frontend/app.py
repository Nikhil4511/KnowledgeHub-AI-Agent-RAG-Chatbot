import streamlit as st

from components import ui
from services import api

st.set_page_config(
    page_title="KnowledgeHub AI", page_icon=":material/hub:", layout="wide", initial_sidebar_state="auto"
)
ui.load_css()
st.logo("assets/logo.svg", size="large")

if not st.session_state.get("token"):
    # Signed out: only the login page exists, and there is no navigation.
    st.navigation([st.Page("pages/login.py", title="Sign in", icon=":material/lock:")], position="hidden").run()
    st.stop()

pages = [
    st.Page("pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/assistant.py", title="AI Assistant", icon=":material/forum:"),
    st.Page("pages/documents.py", title="Documents", icon=":material/description:"),
    st.Page("pages/collections.py", title="Collections", icon=":material/folder_open:"),
    st.Page("pages/history.py", title="Conversation History", icon=":material/history:"),
    st.Page("pages/settings.py", title="Settings", icon=":material/settings:"),
]
nav = st.navigation(pages)

with st.sidebar:
    user = st.session_state.get("user") or {}
    st.markdown(
        f'<div class="kh-user"><div class="kh-user-name">{ui.esc(user.get("display_name", ""))}</div>'
        f'<div class="kh-user-email">{ui.esc(user.get("email", ""))}</div></div>',
        unsafe_allow_html=True,
    )
    if st.button("Sign out", icon=":material/logout:", use_container_width=True):
        api.logout()
        for key in ("token", "user", "conversation_id"):
            st.session_state.pop(key, None)
        st.rerun()

nav.run()
