"""Accounts and login sessions. Passwords use scrypt; session tokens are random and stored only as hashes."""
import base64
import hashlib
import hmac
import re
import secrets
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import AuthSession, User

EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")
MIN_PASSWORD = 8
MAX_FAILURES, WINDOW_SECONDS = 5, 15 * 60

_failures: dict[str, list[float]] = {}


class AuthError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def reset_throttle() -> None:
    _failures.clear()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(digest).decode()


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt_b64, digest_b64 = stored.split("$")
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(digest_b64)
        actual = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def normalize_email(email: str) -> str:
    email = (email or "").strip().lower()
    if not EMAIL_RE.match(email) or len(email) > 254:
        raise AuthError("Enter a valid email address.")
    return email


def register(db: Session, email: str, password: str, display_name: str) -> User:
    if not get_settings().allow_registration:
        raise AuthError("Registration is disabled. Ask an administrator for an account.", 403)
    email = normalize_email(email)
    if len(password) < MIN_PASSWORD:
        raise AuthError(f"Password must be at least {MIN_PASSWORD} characters.")
    if len(password) > 128:
        raise AuthError("Password is too long (maximum 128 characters).")
    name = " ".join((display_name or "").split())[:100] or email.split("@")[0]
    if db.scalar(select(User.id).where(User.email == email)):
        raise AuthError("An account with this email already exists.", 409)
    user = User(email=email, display_name=name, password_hash=hash_password(password))
    db.add(user)
    db.commit()
    return user


def _throttled(email: str) -> bool:
    now = time.time()
    recent = [t for t in _failures.get(email, []) if now - t < WINDOW_SECONDS]
    _failures[email] = recent
    return len(recent) >= MAX_FAILURES


def login(db: Session, email: str, password: str) -> tuple[User, str]:
    email = (email or "").strip().lower()
    if _throttled(email):
        raise AuthError("Too many failed attempts. Try again in 15 minutes.", 429)
    user = db.scalar(select(User).where(User.email == email))
    # Verify even for unknown users so response time does not reveal which emails exist.
    ok = verify_password(password, user.password_hash if user else hash_password("x"))
    if not user or not ok:
        _failures.setdefault(email, []).append(time.time())
        raise AuthError("Incorrect email or password.", 401)
    _failures.pop(email, None)
    token = secrets.token_urlsafe(32)
    db.add(
        AuthSession(
            user_id=user.id,
            token_hash=_token_hash(token),
            expires_at=datetime.now(timezone.utc) + timedelta(days=get_settings().session_days),
        )
    )
    db.execute(delete(AuthSession).where(AuthSession.expires_at < datetime.now(timezone.utc)))
    db.commit()
    return user, token


def user_for_token(db: Session, token: str) -> User | None:
    if not token:
        return None
    sess = db.scalar(select(AuthSession).where(AuthSession.token_hash == _token_hash(token)))
    if not sess or sess.expires_at < datetime.now(timezone.utc):
        return None
    return db.get(User, sess.user_id)


def logout(db: Session, token: str) -> None:
    db.execute(delete(AuthSession).where(AuthSession.token_hash == _token_hash(token)))
    db.commit()
