from functools import lru_cache

from sqlalchemy import (
    Boolean,
    Column,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    UniqueConstraint,
    create_engine,
    select,
    text,
    tuple_,
)

from app.config import get_settings

schema = MetaData()
documents = Table(
    "documents",
    schema,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", String(128), nullable=False, index=True),
    Column("current_version", Integer),
    Column("deleted", Boolean, nullable=False, default=False),
)
versions = Table(
    "document_versions",
    schema,
    Column("document_id", ForeignKey("documents.id"), primary_key=True),
    Column("version", Integer, primary_key=True),
    Column("filename", String(255), nullable=False),
    Column("suffix", String(8), nullable=False),
    Column("digest", String(64), nullable=False),
    Column("size", Integer, nullable=False),
    Column("chunk_count", Integer, nullable=False),
    Column("publication_id", String(36), nullable=False),
    UniqueConstraint("document_id", "digest", "suffix"),
)


@lru_cache
def engine():
    return create_engine(get_settings().database_url, pool_pre_ping=True)


def initialize_catalog() -> None:
    with engine().begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(78103492)"))
        schema.create_all(conn)
        conn.execute(
            text(
                "ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS publication_id VARCHAR(36)"
            )
        )


def published_versions(tenant_id: str, candidates: set[tuple[str, int, str]]):
    if not candidates:
        return set()
    with engine().connect() as conn:
        identity = (
            documents.c.id,
            documents.c.current_version,
            versions.c.publication_id,
        )
        statement = (
            select(*identity)
            .join(
                versions,
                (versions.c.document_id == documents.c.id)
                & (versions.c.version == documents.c.current_version),
            )
            .where(
                documents.c.tenant_id == tenant_id,
                documents.c.deleted.is_(False),
                tuple_(*identity).in_(candidates),
            )
        )
        return {tuple(row) for row in conn.execute(statement)}
