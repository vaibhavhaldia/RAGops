from langchain_core.retrievers import BaseRetriever
from qdrant_client.models import FieldCondition, Filter, MatchValue

from app.storage.document_catalog import published_versions
from app.storage.qdrant import get_vector_store


def tenant_filter(tenant_id: str) -> Filter:

    if not tenant_id.strip():
        raise ValueError("Tenant ID is required")

    return Filter(
        must=[
            FieldCondition(key="metadata.tenant_id", match=MatchValue(value=tenant_id))
        ]
    )


def _publication_identity(document):
    metadata = document.metadata
    return (
        metadata["document_id"],
        metadata["version"],
        metadata.get("publication_id", ""),
    )


def retrieve(question: str, tenant_id: str = "demo", k: int = 3):

    if not question.strip():
        raise ValueError("Question cannot be empty")

    if not 1 <= k <= 20:
        raise ValueError("k must be between 1 and 20")

    scope = tenant_filter(tenant_id)
    store = get_vector_store()
    embedding = store.embeddings.embed_query(question)
    batch_size = max(k, 20)
    results = []
    offset = 0
    while len(results) < k:
        batch = store.similarity_search_with_score_by_vector(
            embedding=embedding,
            k=batch_size,
            filter=scope,
            offset=offset,
        )
        managed = {
            _publication_identity(doc)
            for doc, _ in batch
            if doc.metadata.get("managed")
        }
        active = published_versions(tenant_id, managed)
        results.extend(
            (doc, score)
            for doc, score in batch
            if not doc.metadata.get("managed") or _publication_identity(doc) in active
        )
        if len(batch) < batch_size:
            break
        offset += batch_size
    return results[:k]


class PublishedDocumentRetriever(BaseRetriever):
    tenant_id: str
    k: int

    def _get_relevant_documents(self, query: str, *, run_manager):
        return [doc for doc, _ in retrieve(query, tenant_id=self.tenant_id, k=self.k)]


def get_retriever(tenant_id: str = "demo", k: int = 3):
    if not 1 <= k <= 20:
        raise ValueError("Invalid retrieval limit")
    return PublishedDocumentRetriever(tenant_id=tenant_id, k=k)
