from time import perf_counter

from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm


def main():

    start = perf_counter()

    vector = get_embeddings().embed_query(
        "What is retrieval augmented generation?"
    )

    assert len(vector) > 0

    print("[PASS] Embedding provider")
    print("Dimensions:", len(vector))
    print("Sample:", vector[:5])
    print("Time:", round(perf_counter() - start, 3))

    start = perf_counter()

    response = get_llm().invoke(
        "Explain RAG in one sentence."
    )

    print("\n[PASS] Local LLM provider")
    print("Response:", response.content)
    print("Time:", round(perf_counter() - start, 3))
    print("Metadata:", response.response_metadata)


if __name__ == "__main__":
    main()