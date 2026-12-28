"""Thin HTTP client for the FastAPI backend. No business logic lives in the UI."""
import os

import httpx
import streamlit as st

BASE = os.environ.get("BACKEND_URL", "http://localhost:8000").rstrip("/")


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def token() -> str | None:
    return st.session_state.get("token")


def _request(method: str, path: str, timeout: float = 30, auth: bool = True, **kw):
    headers = dict(kw.pop("headers", {}))
    if auth and token():
        headers["Authorization"] = f"Bearer {token()}"
    try:
        r = httpx.request(method, f"{BASE}/api{path}", timeout=timeout, headers=headers, **kw)
    except httpx.ConnectError as exc:
        raise ApiError("Cannot reach the backend service. Check that it is running.") from exc
    except httpx.TimeoutException as exc:
        raise ApiError("The request timed out. Please try again.") from exc
    if r.status_code == 401 and auth and token():
        # Session expired or revoked: drop it and send the user back to the sign-in page.
        for key in ("token", "user", "conversation_id"):
            st.session_state.pop(key, None)
        st.session_state["auth_notice"] = "Your session has expired. Please sign in again."
        st.rerun()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        if isinstance(detail, list):  # validation errors
            detail = "; ".join(str(d.get("msg", d)) for d in detail)
        raise ApiError(str(detail), r.status_code)
    return None if r.status_code == 204 else r.json()


def login(email: str, password: str):
    return _request("POST", "/auth/login", auth=False, json={"email": email, "password": password})


def register(email: str, password: str, display_name: str):
    return _request(
        "POST", "/auth/register", auth=False,
        json={"email": email, "password": password, "display_name": display_name},
    )


def logout():
    try:
        _request("POST", "/auth/logout")
    except ApiError:
        pass  # the local session is cleared regardless


def health():
    return _request("GET", "/health", timeout=5)


def stats():
    return _request("GET", "/stats")


def list_documents(search=None, status=None, collection_id=None):
    params = {k: v for k, v in {"search": search, "status": status, "collection_id": collection_id}.items() if v}
    return _request("GET", "/documents", params=params)


def upload_document(filename: str, data: bytes, collection_id=None):
    form = {"collection_id": collection_id} if collection_id else {}
    return _request("POST", "/documents/upload", timeout=300, files={"file": (filename, data)}, data=form)


def delete_document(doc_id: str):
    return _request("DELETE", f"/documents/{doc_id}")


def set_document_collection(doc_id: str, collection_id: str | None):
    return _request("PATCH", f"/documents/{doc_id}/collection", json={"collection_id": collection_id})


def fetch_document_file(doc_id: str) -> bytes:
    """Download the original file with the signed-in user's token (called lazily by download buttons)."""
    try:
        r = httpx.get(
            f"{BASE}/api/documents/{doc_id}/file", headers={"Authorization": f"Bearer {token()}"}, timeout=60
        )
        r.raise_for_status()
        return r.content
    except httpx.HTTPError as exc:
        raise ApiError("The original file could not be downloaded.") from exc


def list_collections():
    return _request("GET", "/collections")


def create_collection(name: str, description: str | None):
    return _request("POST", "/collections", json={"name": name, "description": description or None})


def chat(payload: dict):
    return _request("POST", "/chat", timeout=180, json=payload)


def list_conversations():
    return _request("GET", "/conversations")


def get_conversation(conversation_id: str):
    return _request("GET", f"/conversations/{conversation_id}")


def delete_conversation(conversation_id: str):
    return _request("DELETE", f"/conversations/{conversation_id}")
