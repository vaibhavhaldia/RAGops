# Phase 2 · Document ingestion

The API uses the server's `DOCUMENT_TENANT_ID` setting and is intended for a trusted local operator. PostgreSQL records the current document version. Qdrant stores chunks with their tenant, document ID, version, page, and publication ID. Retrieval checks this identity against PostgreSQL before passing managed chunks to the model.

## Run locally

Start native Ollama with the models configured in `.env`, then run these commands from the repository.

```sh
docker compose up -d --wait postgres qdrant
.venv/bin/python -m scripts.smoke_test
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [the API documentation](http://127.0.0.1:8000/docs) to upload, list, replace, or delete documents.

| Method | Path | Behavior |
| --- | --- | --- |
| POST | `/documents` | Upload one multipart `file` field. The same bytes and extension return the existing document within that tenant. |
| GET | `/documents` | List currently published documents. |
| GET | `/documents/{document_id}` | List a document's versions and publication state. |
| POST | `/documents/{document_id}/versions` | Upload a replacement with the multipart `file` field. It becomes current after indexing succeeds. |
| DELETE | `/documents/{document_id}` | Hide all versions, then remove their vectors and local originals. Repeat the request to retry interrupted cleanup. |

Uploads support UTF-8 TXT, Markdown, CSV, HTML, and HTM, plus text-bearing PDFs and DOCX files. The file limit is 10 MiB. Identical version uploads reuse the existing version. Uploading an earlier version's exact bytes returns that version's metadata without making it current. A deleted document ID remains tombstoned, including retries of the original upload.

Ingestion is synchronous. A failed replacement leaves the previous version published. Retrying clears any unpublished disk and vector data at the reused version number before indexing. The publication ID prevents results from a failed attempt being mistaken for the committed version.

## Verify

```sh
.venv/bin/python -m pytest -q
RAGOPS_RUN_INTEGRATION=1 .venv/bin/python -m pytest -q
```

The integration test uses a temporary local directory, Qdrant collection and PostgreSQL tenant. It exercises duplicate uploads, recovery after an interrupted index write, version visibility, tenant filtering and deletion.

[FastAPI file uploads](https://fastapi.tiangolo.com/tutorial/request-files/) · [PostgreSQL explicit locking](https://www.postgresql.org/docs/16/explicit-locking.html)
