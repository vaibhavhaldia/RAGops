from html import escape

from app.config import get_settings
from app.generation.prompts import RAG_PROMPT

MAX_QUESTION_LENGTH = 2000
CHAT_TEMPLATE_RESERVE = 128


def clean_question(question: str) -> str:
    question = question.strip()
    if (
        not question
        or len(question) > MAX_QUESTION_LENGTH
        or any(ord(char) < 32 and char not in "\n\r\t" for char in question)
    ):
        raise ValueError("Enter a valid question of 1 to 2000 characters")
    return question


def retrieval_query(question: str, previous_question: str | None) -> str:
    if previous_question:
        return f"{question}\nPrevious question: {previous_question}"
    return question


def assemble_context(question, previous_question, results):
    settings = get_settings()
    budget = (
        settings.llm_context_window
        - settings.llm_max_output_tokens
        - CHAT_TEMPLATE_RESERVE
    )
    inputs = {"question": escape(question), "history": "", "context": ""}

    def fits() -> bool:
        messages = RAG_PROMPT.format_messages(**inputs)
        return (
            sum(len(message.content.encode("utf-8")) for message in messages) <= budget
        )

    if not fits():
        return inputs, []

    if previous_question:
        inputs["history"] = escape(previous_question)
        if not fits():
            inputs["history"] = ""

    sources = []
    for doc, score in results:
        citation = f"S{len(sources) + 1}"
        previous_context = inputs["context"]
        inputs["context"] = (
            f"{previous_context}\n[{citation}] {escape(doc.page_content)}"
        )
        if not fits():
            inputs["context"] = previous_context
            continue
        sources.append(
            {
                "id": citation,
                "text": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score),
            }
        )
    return inputs, sources
