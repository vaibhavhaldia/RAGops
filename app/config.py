from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

load_dotenv()


class Settings(BaseSettings):

    app_name: str = "RAGOps"
    app_env: str = "development"

    ollama_base_url: str = (
        "http://127.0.0.1:11434"
    )

    llm_model_id: str = "qwen2.5:3b"

    embedding_model_id: str = (
        "nomic-embed-text:v1.5"
    )

    llm_temperature: float = 0.0
    llm_context_window: int = 4096
    llm_max_output_tokens: int = 256

    qdrant_url: str = "http://127.0.0.1:6333"

    qdrant_collection: str = (
        "ragops_nomic_v1"
    )

    database_url: str
    redis_url: str

    ragops_api_url: str = "http://127.0.0.1:8000"
    document_tenant_id: str = "demo"
    document_storage_path: str = (
        "./data/documents"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()