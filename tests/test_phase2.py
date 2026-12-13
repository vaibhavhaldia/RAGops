import io
import os
from uuid import uuid4
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from sqlalchemy import delete, select

from app.config import get_settings
from app.ingestion import documents as ingestion
from app.ingestion.loaders import load_chunks
from app.main import app
from app.retrieval.dense import get_retriever, retrieve
from app.storage import conversations
from app.storage.document_catalog import documents, engine, versions
from app.storage.phase2_files import MAX_BYTES, InvalidDocument, LocalDocumentStorage
from app.storage.qdrant import get_qdrant_client, get_vector_store


@pytest.mark.parametrize(
    ("filename", "payload", "expected"),
    [
        ("file.txt", b"Plain text", "Plain text"),
        ("file.md", b"# Heading", "# Heading"),
        ("file.csv", b"column,value\nitem,12", "item,12"),
        ("file.html", b"<p>Visible text</p><script>hidden</script>", "Visible text"),
    ],
)
def test_text_loaders(tmp_path, filename, payload, expected):
    storage = LocalDocumentStorage(tmp_path)
    chunks = load_chunks(storage.stage(io.BytesIO(payload), filename))
    assert expected in chunks[0].page_content
    assert "hidden" not in chunks[0].page_content
    assert chunks[0].metadata == {"source": filename, "page": 1, "chunk_index": 0}


def test_docx_loader(tmp_path):
    payload = io.BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr(
            "word/document.xml",
            """
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body><w:p><w:r><w:t>Word text</w:t></w:r></w:p></w:body>
            </w:document>
        """,
        )
    payload.seek(0)
    storage = LocalDocumentStorage(tmp_path)
    assert (
        load_chunks(storage.stage(payload, "file.docx"))[0].page_content == "Word text"
    )


@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ("file.txt", b"\x00binary"),
        ("file.pdf", b"bad PDF"),
        ("file.docx", b"bad DOCX"),
    ],
)
def test_invalid_documents(tmp_path, filename, payload):
    storage = LocalDocumentStorage(tmp_path)
    with pytest.raises(InvalidDocument):
        load_chunks(storage.stage(io.BytesIO(payload), filename))


def test_pdf_without_text(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    payload = io.BytesIO()
    writer.write(payload)
    payload.seek(0)
    storage = LocalDocumentStorage(tmp_path)
    with pytest.raises(InvalidDocument, match="no extractable text"):
        load_chunks(storage.stage(payload, "blank.pdf"))


def test_upload_size_is_bounded(tmp_path):
    storage = LocalDocumentStorage(tmp_path)
    with pytest.raises(InvalidDocument, match="10 MiB"):
        storage.stage(io.BytesIO(b"x" * (MAX_BYTES + 1)), "file.txt")
    assert list(storage.quarantine.iterdir()) == []


def test_http_request_size_is_bounded():
    client = TestClient(app)
    response = client.post(
        "/documents",
        content=b"x",
        headers={
            "content-length": str(MAX_BYTES * 2),
        },
    )
    assert response.status_code == 413


@pytest.mark.skipif(
    os.getenv("RAGOPS_RUN_INTEGRATION") != "1", reason="requires local services"
)
def test_upload_version_retry_retrieval_and_delete(tmp_path, monkeypatch):
    settings = get_settings()
    name = f"phase2_test_{uuid4().hex}"
    monkeypatch.setattr(settings, "qdrant_collection", name)
    monkeypatch.setattr(settings, "document_tenant_id", name)
    monkeypatch.setattr(settings, "document_storage_path", str(tmp_path))
    get_vector_store.cache_clear()

    try:
        with TestClient(app) as client:
            first = client.post(
                "/documents", files={"file": ("policy.txt", b"Leave is 14 days")}
            )
            assert first.status_code == 200, first.text
            record = first.json()
            document_id = record["document_id"]
            url = f"/documents/{document_id}"
            assert client.get("/documents").json() == [record]
            assert (
                client.post(
                    "/documents",
                    files={
                        "file": ("policy.txt", b"Leave is 14 days"),
                    },
                ).json()
                == record
            )

            original_index = ingestion.index_documents

            def fail_after_index(chunks):
                original_index(chunks)
                raise RuntimeError("simulated interruption")

            with monkeypatch.context() as interrupted:
                interrupted.setattr(ingestion, "index_documents", fail_after_index)
                with pytest.raises(RuntimeError, match="simulated interruption"):
                    client.post(
                        f"{url}/versions",
                        files={
                            "file": ("policy.txt", b"Leave is 20 days"),
                        },
                    )
            assert [doc.metadata["version"] for doc, _ in retrieve("leave", name)] == [
                1
            ]

            replacement = client.post(
                f"{url}/versions",
                files={
                    "file": (
                        "policy.txt",
                        b"Employees receive 21 days of annual leave per year.",
                    ),
                },
            )
            assert replacement.status_code == 200, replacement.text
            assert replacement.json()["version"] == 2
            assert get_qdrant_client().count(name, exact=True).count == 2
            assert [row["published"] for row in client.get(url).json()] == [False, True]
            assert [
                doc.page_content for doc in get_retriever(name).invoke("leave")
            ] == [
                "Employees receive 21 days of annual leave per year.",
            ]
            assert retrieve("leave", "another-tenant") == []

            initial = client.post(
                "/query",
                json={
                    "question": "How many days of annual leave do employees receive per year?"
                },
            )
            assert initial.status_code == 200, initial.text
            first_turn = initial.json()
            assert first_turn["status"] == "answered", first_turn["reason"]
            assert first_turn["sources"][0]["metadata"]["version"] == 2
            conversation_id = first_turn["conversation_id"]
            conversation_url = f"/conversations/{conversation_id}"
            follow_up = client.post(
                "/query",
                json={
                    "question": "How many days is that?",
                    "conversation_id": conversation_id,
                },
            )
            assert follow_up.status_code == 200, follow_up.text
            assert follow_up.json()["number"] == 2
            assert follow_up.json()["status"] == "answered", follow_up.json()["reason"]
            history = client.get(conversation_url, params={"limit": 1}).json()
            assert history["turns"][0]["number"] == 2
            assert (
                client.get(
                    conversation_url,
                    params={
                        "before": history["next_before"],
                    },
                ).json()["turns"][0]["number"]
                == 1
            )
            with monkeypatch.context() as other_tenant:
                other_tenant.setattr(settings, "document_tenant_id", "another-tenant")
                assert client.get(conversation_url).status_code == 404
                assert (
                    client.post(
                        "/query",
                        json={
                            "question": "Show earlier answers",
                            "conversation_id": conversation_id,
                        },
                    ).status_code
                    == 404
                )

            def fail_cleanup(*args):
                raise RuntimeError("simulated cleanup failure")

            with monkeypatch.context() as interrupted:
                interrupted.setattr(ingestion, "_delete_vectors", fail_cleanup)
                with pytest.raises(RuntimeError, match="simulated cleanup failure"):
                    client.delete(url)
                assert retrieve("leave", name) == []
            assert client.delete(url).status_code == 204
            assert client.delete(url).status_code == 204
            assert client.get(url).status_code == 404
            assert all(
                turn["status"] == "abstained" and not turn["sources"]
                for turn in client.get(conversation_url).json()["turns"]
            )
            assert retrieve("leave", name) == []
            assert not (tmp_path / "originals" / document_id).exists()
    finally:
        get_vector_store.cache_clear()
        if get_qdrant_client().collection_exists(name):
            get_qdrant_client().delete_collection(name)
        with engine().begin() as conn:
            session_ids = select(conversations.conversations.c.id).where(
                conversations.conversations.c.tenant_id == name,
            )
            conn.execute(
                delete(conversations.turns).where(
                    conversations.turns.c.conversation_id.in_(session_ids),
                )
            )
            conn.execute(
                delete(conversations.conversations).where(
                    conversations.conversations.c.tenant_id == name,
                )
            )
            ids = select(documents.c.id).where(documents.c.tenant_id == name)
            conn.execute(delete(versions).where(versions.c.document_id.in_(ids)))
            conn.execute(delete(documents).where(documents.c.tenant_id == name))
