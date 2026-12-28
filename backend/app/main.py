import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import select

from app.api.routes import router, secured
from app.config import get_settings
from app.database import SessionLocal
from app.models import Collection

DEFAULT_COLLECTIONS = [
    ("HR", "Policies, onboarding and employee documents"),
    ("Finance", "Reports, invoices and spreadsheets"),
    ("Legal", "Agreements and contracts"),
    ("Engineering", "Technical documentation and specifications"),
    ("General", "Everything else"),
]

logging.basicConfig(level=get_settings().log_level)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Seed empty organisational groupings on first start (no documents or statistics are fabricated).
    with SessionLocal() as db:
        if not db.scalar(select(Collection.id).limit(1)):
            for name, desc in DEFAULT_COLLECTIONS:
                db.add(Collection(name=name, description=desc))
            db.commit()
    yield


app = FastAPI(
    title="KnowledgeHub AI",
    description="Enterprise document intelligence with grounded, cited answers.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)
app.include_router(secured)
