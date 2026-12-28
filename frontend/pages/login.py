import streamlit as st

from components import ui
from services import api

st.markdown('<div class="kh-auth-spacer"></div>', unsafe_allow_html=True)
_, centre, _ = st.columns([1, 2, 1])

with centre:
    st.markdown(
        '<div class="kh-auth-brand"><div class="kh-brand-mark">KH</div>'
        '<div class="kh-title" style="margin:10px 0 2px 0">KnowledgeHub AI</div>'
        '<div class="kh-subtitle">Sign in to search and manage your documents.</div></div>',
        unsafe_allow_html=True,
    )
    notice = st.session_state.pop("auth_notice", None)
    if notice:
        st.info(notice)

    def finish(resp: dict) -> None:
        st.session_state["token"] = resp["token"]
        st.session_state["user"] = resp["user"]
        st.rerun()

    sign_in, create = st.tabs(["Sign in", "Create account"])
    with sign_in:
        with st.form("login_form"):
            email = st.text_input("Email", autocomplete="email")
            password = st.text_input("Password", type="password", autocomplete="current-password")
            if st.form_submit_button("Sign in", type="primary", use_container_width=True):
                if not email or not password:
                    st.error("Enter your email and password.")
                else:
                    try:
                        finish(api.login(email, password))
                    except api.ApiError as exc:
                        st.error(str(exc))
    with create:
        with st.form("register_form"):
            name = st.text_input("Name", autocomplete="name")
            email2 = st.text_input("Email", key="reg_email", autocomplete="email")
            pw1 = st.text_input("Password (at least 8 characters)", type="password", key="reg_pw", autocomplete="new-password")
            pw2 = st.text_input("Confirm password", type="password", key="reg_pw2", autocomplete="new-password")
            if st.form_submit_button("Create account", type="primary", use_container_width=True):
                if pw1 != pw2:
                    st.error("The passwords do not match.")
                else:
                    try:
                        finish(api.register(email2, pw1, name))
                    except api.ApiError as exc:
                        st.error(str(exc))
