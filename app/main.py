from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID

from fastapi import FastAPI, File, Request, Response, UploadFile
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException

from app.config import get_settings
from app.ingestion.documents import (
    DocumentDeleted,
    DocumentNotFound,
    delete_document,
    document_history,
    ingest,
    list_documents,
)
from app.query_api import router as query_router
from app.storage.document_catalog import initialize_catalog
from app.storage.phase2_files import MAX_BYTES, InvalidDocument

MAX_REQUEST_BYTES = MAX_BYTES + 64 * 1024
REQUEST_TOO_LARGE = "Upload request exceeds the size limit"


class UploadSizeLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        headers = dict(scope["headers"])
        length = headers.get(b"content-length", b"")
        if length.isdigit() and int(length) > MAX_REQUEST_BYTES:
            await JSONResponse({"detail": REQUEST_TOO_LARGE}, status_code=413)(
                scope, receive, send
            )
            return

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_REQUEST_BYTES:
                # The multipart parser closes temporary files on this error.
                raise MultiPartException(REQUEST_TOO_LARGE)
            return message

        await self.app(scope, limited_receive, send)


@asynccontextmanager
async def lifespan(app):
    initialize_catalog()
    yield


app = FastAPI(title="RAGOps", lifespan=lifespan)
app.add_middleware(UploadSizeLimit)
app.include_router(query_router)


@app.exception_handler(HTTPException)
async def upload_http_error(request: Request, exc: HTTPException):
    if exc.detail == REQUEST_TOO_LARGE:
        return JSONResponse({"detail": REQUEST_TOO_LARGE}, status_code=413)
    return await http_exception_handler(request, exc)


@app.exception_handler(InvalidDocument)
async def invalid_document(request: Request, exc: InvalidDocument):
    status = 413 if str(exc) == "Maximum file size is 10 MiB" else 422
    return JSONResponse({"detail": str(exc)}, status_code=status)


@app.exception_handler(DocumentNotFound)
async def document_not_found(request: Request, exc: DocumentNotFound):
    return JSONResponse({"detail": "Document not found"}, status_code=404)


@app.exception_handler(DocumentDeleted)
async def document_deleted(request: Request, exc: DocumentDeleted):
    return JSONResponse({"detail": "Document has been deleted"}, status_code=409)


@app.post("/documents")
def upload(file: Annotated[UploadFile, File()]):
    return ingest(get_settings().document_tenant_id, file.file, file.filename or "")


@app.get("/documents")
def documents():
    return list_documents(get_settings().document_tenant_id)


@app.get("/documents/{document_id}")
def history(document_id: UUID):
    return document_history(get_settings().document_tenant_id, str(document_id))


@app.post("/documents/{document_id}/versions")
def upload_version(document_id: UUID, file: Annotated[UploadFile, File()]):
    return ingest(
        get_settings().document_tenant_id,
        file.file,
        file.filename or "",
        str(document_id),
    )


@app.delete("/documents/{document_id}", status_code=204)
def delete(document_id: UUID):
    delete_document(get_settings().document_tenant_id, str(document_id))
    return Response(status_code=204)
