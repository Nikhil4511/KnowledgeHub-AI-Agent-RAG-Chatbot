from fastapi import Depends, Header, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User
from app.services import auth_service


def bearer_token(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Sign in required.", headers={"WWW-Authenticate": "Bearer"})
    return authorization[7:].strip()


def current_user(token: str = Depends(bearer_token), db: Session = Depends(get_db)) -> User:
    user = auth_service.user_for_token(db, token)
    if not user:
        raise HTTPException(401, "Your session has expired. Please sign in again.", headers={"WWW-Authenticate": "Bearer"})
    return user
