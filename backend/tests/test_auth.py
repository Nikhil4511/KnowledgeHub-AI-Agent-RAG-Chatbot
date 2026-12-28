import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models import AuthSession
from app.agents.state import RagDeps
from app.database import SessionLocal
from app.services import chat_service
from tests.conftest import ScriptedLLM, fake_vector, signed_in_client

POLICY = b"# Policy\n\n## Maternity Leave\nEmployees get 20 weeks of paid maternity leave.\n"


def anon():
    return TestClient(app)


def test_register_login_me_logout_cycle():
    c = anon()
    r = c.post("/api/auth/register", json={"email": "Ann@Example.com", "password": "longenough1", "display_name": "Ann"})
    assert r.status_code == 201 and r.json()["user"]["email"] == "ann@example.com"
    assert "password" not in r.text and "hash" not in r.text

    r = c.post("/api/auth/login", json={"email": "ann@example.com", "password": "longenough1"})
    token = r.json()["token"]
    h = {"Authorization": f"Bearer {token}"}
    assert c.get("/api/auth/me", headers=h).json()["display_name"] == "Ann"

    assert c.post("/api/auth/logout", headers=h).status_code == 204
    assert c.get("/api/auth/me", headers=h).status_code == 401  # token is dead server-side


def test_registration_validation():
    c = anon()
    assert c.post("/api/auth/register", json={"email": "nope", "password": "longenough1"}).status_code == 400
    assert c.post("/api/auth/register", json={"email": "a@b.co", "password": "short"}).status_code == 400
    assert c.post("/api/auth/register", json={"email": "a@b.co", "password": "longenough1"}).status_code == 201
    assert c.post("/api/auth/register", json={"email": "A@B.co", "password": "longenough1"}).status_code == 409


def test_registration_can_be_disabled(monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "allow_registration", False)
    assert anon().post("/api/auth/register", json={"email": "a@b.co", "password": "longenough1"}).status_code == 403


def test_wrong_password_and_unknown_user_look_identical():
    c = signed_in_client("real@example.com")
    a = anon().post("/api/auth/login", json={"email": "real@example.com", "password": "wrong-password"})
    b = anon().post("/api/auth/login", json={"email": "ghost@example.com", "password": "wrong-password"})
    assert a.status_code == b.status_code == 401 and a.json() == b.json()


def test_login_is_throttled_after_repeated_failures():
    signed_in_client("real@example.com")
    c = anon()
    codes = [c.post("/api/auth/login", json={"email": "real@example.com", "password": "bad"}).status_code for _ in range(6)]
    assert codes[:5] == [401] * 5 and codes[5] == 429
    # even the right password is refused while throttled
    assert c.post("/api/auth/login", json={"email": "real@example.com", "password": "correct horse"}).status_code == 429


def test_password_is_hashed_in_database():
    from sqlalchemy import select

    from app.models import User

    signed_in_client("h@example.com", "my secret pass")
    with SessionLocal() as db:
        stored = db.scalar(select(User.password_hash))
    assert stored.startswith("scrypt$") and "my secret pass" not in stored


def test_expired_session_is_rejected():
    from datetime import datetime, timedelta, timezone

    c = signed_in_client()
    with SessionLocal() as db:
        for s in db.query(AuthSession):
            s.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
    assert c.get("/api/auth/me").status_code == 401


@pytest.mark.parametrize(
    "method,path",
    [("GET", "/api/documents"), ("GET", "/api/stats"), ("GET", "/api/collections"), ("GET", "/api/conversations"),
     ("POST", "/api/chat"), ("POST", "/api/documents/upload"), ("GET", "/api/auth/me")],
)
def test_protected_endpoints_require_login(method, path):
    r = anon().request(method, path, json={"question": "x"} if method == "POST" else None)
    assert r.status_code == 401
    bad = anon().request(method, path, headers={"Authorization": "Bearer not-a-real-token"})
    assert bad.status_code == 401


def test_health_stays_public():
    assert anon().get("/api/health").status_code == 200


# ---- data isolation between users ---------------------------------------------------------------
@pytest.fixture
def two_users(monkeypatch):
    def deps_for(db):
        return RagDeps(
            db=db, embed_query=fake_vector, llm_json=ScriptedLLM({"sufficient": True, "answer": "20 weeks. [S1]"}),
            call_external=lambda *a: None, top_k=6, candidate_k=30, similarity_threshold=0.05, rerank_threshold=0.15,
        )

    monkeypatch.setattr(chat_service, "default_deps", deps_for)
    return signed_in_client("alice@example.com"), signed_in_client("bob@example.com")


def upload(c, data=POLICY, name="policy.md"):
    return c.post("/api/documents/upload", files={"file": (name, data, "text/markdown")})


def test_users_cannot_see_or_touch_each_others_documents(two_users):
    alice, bob = two_users
    doc = upload(alice).json()
    assert bob.get("/api/documents").json() == []
    assert bob.get(f"/api/documents/{doc['id']}").status_code == 404
    assert bob.get(f"/api/documents/{doc['id']}/file").status_code == 404
    assert bob.delete(f"/api/documents/{doc['id']}").status_code == 404
    assert bob.patch(f"/api/documents/{doc['id']}/collection", json={"collection_id": None}).status_code == 404
    assert alice.get(f"/api/documents/{doc['id']}").status_code == 200  # untouched


def test_same_file_can_be_uploaded_by_two_users(two_users):
    alice, bob = two_users
    assert upload(alice).status_code == 201
    assert upload(bob).status_code == 201  # not reported as a duplicate of Alice's file
    assert upload(alice, name="again.md").status_code == 409


def test_chat_never_retrieves_another_users_documents(two_users):
    alice, bob = two_users
    upload(alice)
    assert alice.post("/api/chat", json={"question": "maternity leave weeks"}).json()["message"]["abstained"] is False
    reply = bob.post("/api/chat", json={"question": "maternity leave weeks"}).json()["message"]
    assert reply["abstained"] is True and reply["sources"] == []
    # naming Alice's document id explicitly does not help
    doc_id = alice.get("/api/documents").json()[0]["id"]
    reply = bob.post("/api/chat", json={"question": "maternity leave weeks", "document_ids": [doc_id]}).json()["message"]
    assert reply["abstained"] is True


def test_conversations_are_private(two_users):
    alice, bob = two_users
    upload(alice)
    cid = alice.post("/api/chat", json={"question": "maternity leave weeks"}).json()["conversation_id"]
    assert bob.get("/api/conversations").json() == []
    assert bob.get(f"/api/conversations/{cid}").status_code == 404
    assert bob.delete(f"/api/conversations/{cid}").status_code == 404
    assert bob.post("/api/chat", json={"question": "hi", "conversation_id": cid}).status_code == 404
    assert alice.get(f"/api/conversations/{cid}").status_code == 200


def test_stats_and_collection_counts_are_per_user(two_users):
    alice, bob = two_users
    upload(alice)
    assert alice.get("/api/stats").json()["total_documents"] == 1
    s = bob.get("/api/stats").json()
    assert s["total_documents"] == 0 and s["storage_bytes"] == 0 and s["total_chunks"] == 0
