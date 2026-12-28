"""users, login sessions, per-user ownership

Revision ID: 0002
Revises: 0001
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

UUID = pg.UUID(as_uuid=True)
TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", UUID, primary_key=True),
        sa.Column("email", sa.String(254), nullable=False, unique=True),
        sa.Column("display_name", sa.String(100), nullable=False),
        sa.Column("password_hash", sa.String(256), nullable=False),
        sa.Column("created_at", TS, nullable=False),
    )
    op.create_table(
        "auth_sessions",
        sa.Column("id", UUID, primary_key=True),
        sa.Column("user_id", UUID, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("created_at", TS, nullable=False),
        sa.Column("expires_at", TS, nullable=False),
    )
    op.create_index("ix_auth_sessions_user_id", "auth_sessions", ["user_id"])
    op.create_index("ix_auth_sessions_expires_at", "auth_sessions", ["expires_at"])

    op.drop_constraint("uq_documents_file_hash", "documents", type_="unique")
    op.create_unique_constraint("uq_documents_owner_file_hash", "documents", ["owner_id", "file_hash"])
    op.create_foreign_key("fk_documents_owner", "documents", "users", ["owner_id"], ["id"], ondelete="CASCADE")
    op.create_foreign_key(
        "fk_conversations_owner", "conversations", "users", ["owner_id"], ["id"], ondelete="CASCADE"
    )


def downgrade() -> None:
    op.drop_constraint("fk_conversations_owner", "conversations", type_="foreignkey")
    op.drop_constraint("fk_documents_owner", "documents", type_="foreignkey")
    op.drop_constraint("uq_documents_owner_file_hash", "documents", type_="unique")
    op.create_unique_constraint("uq_documents_file_hash", "documents", ["file_hash"])
    op.drop_table("auth_sessions")
    op.drop_table("users")
