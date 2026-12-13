from functools import lru_cache

from langchain_ollama import ChatOllama
from langchain_core.language_models import BaseChatModel

from app.config import get_settings


@lru_cache
def get_llm() -> BaseChatModel:

    settings = get_settings()

    return ChatOllama(
        model=settings.llm_model_id,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
        num_ctx=settings.llm_context_window,
        num_predict=settings.llm_max_output_tokens,
        client_kwargs={"timeout": 120.0}
    )