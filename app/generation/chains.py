from time import perf_counter

from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, ValidationError

from app.generation.citations import ABSTENTION, extract_citations, validate_citations
from app.generation.context import assemble_context, clean_question, retrieval_query
from app.generation.prompts import RAG_PROMPT
from app.providers.llm import get_llm
from app.retrieval.dense import retrieve


class GeneratedAnswer(BaseModel):
    answer: str
    source_ids: list[str]


def abstain(reason: str) -> dict:

    return {
        "answer": ABSTENTION,
        "sources": [],
        "status": "abstained",
        "reason": reason,
    }


def ask(
    question: str,
    tenant_id: str = "demo",
    k: int = 3,
    *,
    previous_question: str | None = None,
) -> dict:

    question = clean_question(question)

    started = perf_counter()

    # Stage 1: Retrieval
    results = retrieve(
        question=retrieval_query(question, previous_question), tenant_id=tenant_id, k=k
    )

    retrieval_ms = (perf_counter() - started) * 1000

    if not results:
        return abstain("No documents retrieved")

    # Stage 2: Context assembly
    inputs, sources = assemble_context(question, previous_question, results)
    if not sources:
        return abstain("No retrieved passages fit the context budget")

    # Stage 3: LCEL generation
    chain = (
        RAG_PROMPT
        | get_llm().bind(format=GeneratedAnswer.model_json_schema())
        | StrOutputParser()
    )

    inference_start = perf_counter()

    raw_answer = chain.invoke(inputs)
    try:
        response = GeneratedAnswer.model_validate_json(raw_answer)
    except ValidationError:
        return abstain("Model output did not match the answer format")
    answer = response.answer.strip()

    inference_ms = (perf_counter() - inference_start) * 1000

    # Stage 4: Output validation
    if answer == ABSTENTION:
        return abstain("Model found insufficient evidence")

    allowed_ids = {source["id"] for source in sources}
    cited_ids = set(response.source_ids)
    if not answer or not cited_ids or not cited_ids.issubset(allowed_ids):
        return abstain("Citation validation failed")
    inline_ids = extract_citations(answer)
    if not inline_ids.issubset(cited_ids):
        return abstain("Citation validation failed")
    missing = [
        f"[{source['id']}]"
        for source in sources
        if source["id"] in cited_ids - inline_ids
    ]
    answer = " ".join([answer, *missing])
    if not validate_citations(answer, allowed_ids):
        return abstain("Citation validation failed")

    # Stage 5: Response
    return {
        "answer": answer,
        "status": "answered",
        "sources": [source for source in sources if source["id"] in cited_ids],
        "metrics": {
            "retrieval_ms": round(retrieval_ms, 2),
            "inference_ms": round(inference_ms, 2),
            "total_ms": round((perf_counter() - started) * 1000, 2),
        },
    }
