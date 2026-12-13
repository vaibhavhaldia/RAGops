from langchain_core.documents import Document

from app.ingestion.indexer import document_point_id

from app.generation.citations import (
    validate_citations
)


def make_document(
    tenant="demo",
    version=1,
    chunk=0
):

    return Document(
        page_content="Sample text",
        metadata={
            "tenant_id": tenant,
            "document_id": "doc-001",
            "page": 1,
            "version": version,
            "chunk_index": chunk
        }
    )


def test_deterministic_point_id():

    first = make_document()
    second = make_document()

    assert document_point_id(
        first
    ) == document_point_id(second)


def test_tenant_isolation_ids():

    assert document_point_id(
        make_document(tenant="a")
    ) != document_point_id(
        make_document(tenant="b")
    )


def test_document_version_ids():

    assert document_point_id(
        make_document(version=1)
    ) != document_point_id(
        make_document(version=2)
    )


def test_chunk_ids():

    assert document_point_id(
        make_document(chunk=0)
    ) != document_point_id(
        make_document(chunk=1)
    )


def test_valid_citation():

    assert validate_citations(
        "The answer is 24. [S1]",
        {"S1", "S2"}
    )


def test_invalid_citation():

    assert not validate_citations(
        "The answer is 24. [S99]",
        {"S1", "S2"}
    )


def test_missing_citation():

    assert not validate_citations(
        "The answer is 24.",
        {"S1", "S2"}
    )


def test_abstention():

    assert validate_citations(
        "Insufficient evidence.",
        set()
    )