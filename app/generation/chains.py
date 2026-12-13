from time import perf_counter

from langchain_core.output_parsers import (
    StrOutputParser
)

from app.providers.llm import get_llm
from app.retrieval.dense import retrieve

from app.generation.prompts import RAG_PROMPT

from app.generation.citations import (
    ABSTENTION,
    extract_citations,
    validate_citations
)


def abstain(reason: str) -> dict:

    return {
        "answer": ABSTENTION,
        "sources": [],
        "status": "abstained",
        "reason": reason
    }


def ask(
    question: str,
    tenant_id: str = "demo",
    k: int = 3
) -> dict:

    question = question.strip()

    if not question or len(question) > 2000:
        raise ValueError("Invalid question length")

    started = perf_counter()

    # Stage 1: Retrieval
    results = retrieve(
        question=question,
        tenant_id=tenant_id,
        k=k
    )

    retrieval_ms = (
        perf_counter() - started
    ) * 1000

    if not results:
        return abstain("No documents retrieved")

    # Stage 2: Context assembly
    sources = []

    for index, (doc, score) in enumerate(
        results, start=1
    ):

        sources.append({
            "id": f"S{index}",
            "text": doc.page_content,
            "metadata": doc.metadata,
            "score": float(score)
        })

    context = "\n\n".join(
        f"[{source['id']}] {source['text']}"
        for source in sources
    )

    # Stage 3: LCEL generation
    chain = (
        RAG_PROMPT
        | get_llm()
        | StrOutputParser()
    )

    inference_start = perf_counter()

    answer = chain.invoke({
        "question": question,
        "context": context
    }).strip()

    inference_ms = (
        perf_counter() - inference_start
    ) * 1000

    # Stage 4: Output validation
    if answer == ABSTENTION:
        return abstain("Model found insufficient evidence")

    allowed_ids = {
        source["id"]
        for source in sources
    }

    if not validate_citations(
        answer,
        allowed_ids
    ):
        return abstain("Citation validation failed")

    cited_ids = extract_citations(answer)

    # Stage 5: Response
    return {
        "answer": answer,
        "status": "answered",
        "sources": [
            source
            for source in sources
            if source["id"] in cited_ids
        ],
        "metrics": {
            "retrieval_ms": round(
                retrieval_ms, 2
            ),
            "inference_ms": round(
                inference_ms, 2
            ),
            "total_ms": round(
                (perf_counter() - started) * 1000,
                2
            )
        }
    }