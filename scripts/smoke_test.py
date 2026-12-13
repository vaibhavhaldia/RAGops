import json

from langchain_core.documents import Document

from app.config import get_settings

from app.providers.embeddings import (
    get_embeddings,
    get_embedding_dimension
)

from app.providers.llm import get_llm

from app.storage.qdrant import get_qdrant_client

from app.ingestion.sample_documents import (
    get_sample_documents
)

from app.ingestion.indexer import index_documents

from app.retrieval.dense import retrieve

from app.generation.chains import ask


def main():

    settings = get_settings()

    print("\n=== RAGOps Phase 1 ===\n")

    # 1. Embeddings
    vector = get_embeddings().embed_query(
        "Infrastructure test"
    )

    assert len(vector) == get_embedding_dimension()

    print("[PASS] Local embedding provider")
    print("Dimensions:", len(vector))

    # 2. LLM
    response = get_llm().invoke(
        "Reply briefly with OK."
    )

    assert response.content

    print("[PASS] Local LLM provider")

    # 3. Vector database
    client = get_qdrant_client()
    client.get_collections()

    print("[PASS] Qdrant connectivity")

    # 4. Indexing
    documents = get_sample_documents()
    ids = index_documents(documents)

    assert len(ids) == 5

    print("[PASS] Five sample documents indexed")

    # 5. Idempotency
    count_before = client.count(
        collection_name=settings.qdrant_collection,
        exact=True
    ).count

    index_documents(documents)

    count_after = client.count(
        collection_name=settings.qdrant_collection,
        exact=True
    ).count

    assert count_before == count_after

    print("[PASS] Idempotent indexing")

    # 6. Semantic retrieval
    question = (
        "How much paid vacation do employees get?"
    )

    results = retrieve(question, k=3)

    assert results

    assert (
        results[0][0].metadata["document_id"]
        == "policy-001"
    )

    print("[PASS] Semantic retrieval")

    # 7. Tenant filtering
    isolated_doc = Document(
        page_content="Restricted tenant test record",
        metadata={
            "tenant_id": "isolated-test",
            "document_id": "test-001",
            "source": "test.txt",
            "page": 1,
            "version": 1,
            "chunk_index": 0
        }
    )

    control_ids = index_documents([isolated_doc])

    try:
        isolated_results = retrieve(
            "Restricted tenant test record",
            tenant_id="isolated-test"
        )

        assert isolated_results

        assert all(
            doc.metadata["tenant_id"] == "isolated-test"
            for doc, _ in isolated_results
        )

        demo_results = retrieve(
            "Restricted tenant test record",
            tenant_id="demo"
        )

        assert demo_results

        assert all(
            doc.metadata["tenant_id"] == "demo"
            for doc, _ in demo_results
        )

        print("[PASS] Tenant metadata filtering")

    finally:
        client.delete(
            collection_name=settings.qdrant_collection,
            points_selector=control_ids,
            wait=True
        )

    # 8. Grounded generation
    response = ask(question)

    assert response["status"] == "answered"
    assert "24" in response["answer"]

    assert any(
        source["metadata"]["document_id"] == "policy-001"
        for source in response["sources"]
    )

    print("[PASS] Cited answer generated")

    print("\n--- Final response ---")

    print(json.dumps(
        response,
        indent=2
    ))

    print("\nPhase 1 smoke test passed.")


if __name__ == "__main__":
    main()