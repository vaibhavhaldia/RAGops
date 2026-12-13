import json

from uuid import uuid5, NAMESPACE_URL

from langchain_core.documents import Document

from app.storage.qdrant import get_vector_store


def document_point_id(
    document: Document
) -> str:

    metadata = document.metadata

    identity = json.dumps([
        metadata["tenant_id"],
        metadata["document_id"],
        metadata["version"],
        metadata["page"],
        metadata["chunk_index"]
    ])

    return str(
        uuid5(NAMESPACE_URL, identity)
    )


def index_documents(
    documents: list[Document]
) -> list[str]:

    if not documents:
        return []

    ids = [
        document_point_id(document)
        for document in documents
    ]

    store = get_vector_store()

    store.add_documents(
        documents=documents,
        ids=ids
    )

    return ids