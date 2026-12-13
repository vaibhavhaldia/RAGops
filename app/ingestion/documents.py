import json
from pathlib import Path
from typing import BinaryIO
from uuid import NAMESPACE_URL, uuid4, uuid5

from qdrant_client.models import FieldCondition, Filter, MatchValue
from sqlalchemy import func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.config import get_settings
from app.ingestion.indexer import index_documents
from app.ingestion.loaders import load_chunks
from app.storage.document_catalog import documents, engine, versions
from app.storage.phase2_files import LocalDocumentStorage
from app.storage.qdrant import get_qdrant_client


class DocumentNotFound(Exception):
    pass


class DocumentDeleted(Exception):
    pass


def _storage():
    return LocalDocumentStorage(Path(get_settings().document_storage_path))


def _document_query(tenant_id: str, document_id: str):
    return select(documents).where(
        documents.c.id == document_id,
        documents.c.tenant_id == tenant_id,
    )


def _delete_vectors(tenant_id: str, document_id: str, version: int | None = None):
    conditions = [
        FieldCondition(key="metadata.managed", match=MatchValue(value=True)),
        FieldCondition(key="metadata.tenant_id", match=MatchValue(value=tenant_id)),
        FieldCondition(key="metadata.document_id", match=MatchValue(value=document_id)),
    ]
    if version is not None:
        conditions.append(
            FieldCondition(key="metadata.version", match=MatchValue(value=version))
        )
    client = get_qdrant_client()
    collection = get_settings().qdrant_collection
    if client.collection_exists(collection):
        client.delete(
            collection_name=collection,
            points_selector=Filter(must=conditions),
            wait=True,
        )


def _describe(row, published: bool):
    return {
        **{key: value for key, value in row.items() if key != "publication_id"},
        "published": published,
    }


def ingest(
    tenant_id: str, stream: BinaryIO, filename: str, document_id: str | None = None
):
    storage = _storage()
    staged = storage.stage(stream, filename)
    try:
        is_create = document_id is None
        if is_create:
            identity = json.dumps(
                ["ragops-upload", tenant_id, staged.digest, staged.suffix]
            )
            document_id = str(uuid5(NAMESPACE_URL, identity))

        with engine().begin() as conn:
            if is_create:
                conn.execute(
                    pg_insert(documents)
                    .values(
                        id=document_id,
                        tenant_id=tenant_id,
                    )
                    .on_conflict_do_nothing(index_elements=[documents.c.id])
                )

            record = (
                conn.execute(_document_query(tenant_id, document_id).with_for_update())
                .mappings()
                .one_or_none()
            )
            if record is None:
                raise DocumentNotFound
            if record["deleted"]:
                raise DocumentDeleted

            existing = (
                conn.execute(
                    select(versions).where(
                        versions.c.document_id == document_id,
                        versions.c.digest == staged.digest,
                        versions.c.suffix == staged.suffix,
                    )
                )
                .mappings()
                .one_or_none()
            )
            if existing is not None:
                return _describe(
                    existing, existing["version"] == record["current_version"]
                )

            chunks = load_chunks(staged)
            version = (
                conn.scalar(
                    select(func.max(versions.c.version)).where(
                        versions.c.document_id == document_id,
                    )
                )
                or 0
            ) + 1
            publication_id = str(uuid4())
            for chunk in chunks:
                chunk.metadata.update(
                    tenant_id=tenant_id,
                    document_id=document_id,
                    version=version,
                    managed=True,
                    publication_id=publication_id,
                )

            # Clear residue from an interrupted attempt before reusing its version.
            storage.remove_version(document_id, version)
            _delete_vectors(tenant_id, document_id, version)
            storage.publish(staged, document_id, version)
            index_documents(chunks)

            values = {
                "document_id": document_id,
                "version": version,
                "filename": staged.filename,
                "suffix": staged.suffix,
                "digest": staged.digest,
                "size": staged.size,
                "chunk_count": len(chunks),
                "publication_id": publication_id,
            }
            conn.execute(insert(versions).values(**values))
            conn.execute(
                update(documents)
                .where(documents.c.id == document_id)
                .values(current_version=version)
            )
        return _describe(values, published=True)
    finally:
        staged.path.unlink(missing_ok=True)


def list_documents(tenant_id: str):
    with engine().connect() as conn:
        statement = (
            select(versions)
            .join(
                documents,
                (documents.c.id == versions.c.document_id)
                & (documents.c.current_version == versions.c.version),
            )
            .where(documents.c.tenant_id == tenant_id, documents.c.deleted.is_(False))
        )
        return [
            _describe(row, published=True) for row in conn.execute(statement).mappings()
        ]


def document_history(tenant_id: str, document_id: str):
    with engine().connect() as conn:
        record = (
            conn.execute(_document_query(tenant_id, document_id))
            .mappings()
            .one_or_none()
        )
        if record is None or record["deleted"]:
            raise DocumentNotFound
        statement = (
            select(versions)
            .where(versions.c.document_id == document_id)
            .order_by(
                versions.c.version,
            )
        )
        return [
            _describe(row, row["version"] == record["current_version"])
            for row in conn.execute(statement).mappings()
        ]


def delete_document(tenant_id: str, document_id: str) -> None:
    with engine().begin() as conn:
        result = conn.execute(
            update(documents)
            .where(
                documents.c.id == document_id,
                documents.c.tenant_id == tenant_id,
            )
            .values(deleted=True, current_version=None)
            .returning(documents.c.id)
        )
        if result.scalar_one_or_none() is None:
            raise DocumentNotFound

    # The committed tombstone hides the document even if cleanup needs a retry.
    with engine().begin() as conn:
        conn.execute(_document_query(tenant_id, document_id).with_for_update()).one()
        _delete_vectors(tenant_id, document_id)
        _storage().remove_document(document_id)
