from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from app.config import get_settings


class NomicEmbeddings(Embeddings):

    def __init__(self):

        settings = get_settings()

        self.client = OllamaEmbeddings(
            model=settings.embedding_model_id,
            base_url=settings.ollama_base_url
        )

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        return self.client.embed_documents([
            f"search_document: {text}"
            for text in texts
        ])

    def embed_query(
        self,
        text: str
    ) -> list[float]:

        return self.client.embed_query(
            f"search_query: {text}"
        )


@lru_cache
def get_embeddings() -> Embeddings:

    return NomicEmbeddings()


@lru_cache
def get_embedding_dimension() -> int:

    vector = get_embeddings().embed_query(
        "dimension check"
    )

    return len(vector)