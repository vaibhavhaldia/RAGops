from functools import lru_cache

from qdrant_client import QdrantClient

from qdrant_client.models import (
    Distance,
    VectorParams
)

from langchain_qdrant import QdrantVectorStore

from app.config import get_settings

from app.providers.embeddings import (
    get_embeddings,
    get_embedding_dimension
)


@lru_cache
def get_qdrant_client() -> QdrantClient:

    settings = get_settings()

    return QdrantClient(
        url=settings.qdrant_url,
        timeout=10
    )


def initialize_collection():

    settings = get_settings()
    client = get_qdrant_client()
    dimension = get_embedding_dimension()

    if not client.collection_exists(
        settings.qdrant_collection
    ):

        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(
                size=dimension,
                distance=Distance.COSINE
            )
        )

    else:

        info = client.get_collection(
            settings.qdrant_collection
        )

        config = info.config.params.vectors

        if (
            not isinstance(config, VectorParams)
            or config.size != dimension
            or config.distance != Distance.COSINE
        ):
            raise ValueError(
                "Incompatible vector collection. "
                "Create a new versioned collection."
            )


@lru_cache
def get_vector_store() -> QdrantVectorStore:

    initialize_collection()

    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=get_settings().qdrant_collection,
        embedding=get_embeddings()
    )