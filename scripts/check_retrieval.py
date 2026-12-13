from app.ingestion.sample_documents import (
    get_sample_documents
)

from app.ingestion.indexer import index_documents
from app.retrieval.dense import retrieve


def main():

    documents = get_sample_documents()

    ids = index_documents(documents)

    print("Indexed documents:", len(ids))

    question = (
        "How much paid vacation do employees get?"
    )

    results = retrieve(question, k=3)

    print("\nQuestion:", question)

    for rank, (doc, score) in enumerate(
        results, start=1
    ):

        print(f"\nRank: {rank}")
        print(f"Score: {score:.4f}")
        print("Text:", doc.page_content)
        print("Source:", doc.metadata["source"])


if __name__ == "__main__":
    main()