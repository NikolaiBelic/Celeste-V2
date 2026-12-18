from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.memory.semantic.embedding_repository import (
    SemanticEmbeddingRepository,
)


class SemanticIndexer:

    def __init__(
        self,
        embeddings: OllamaEmbeddingProvider,
        repository: SemanticEmbeddingRepository,
    ) -> None:

        self.embeddings = embeddings
        self.repository = repository

    async def index(
        self,
        observation_id: int,
        content: str,
    ) -> None:

        if not content.strip():

            raise ValueError(
                "Observation content cannot be empty"
            )

        existing = self.repository.get(
            observation_id,
            self.embeddings.model,
        )

        if existing is not None:

            return

        vectors = await self.embeddings.embed(
            [content]
        )

        if len(vectors) != 1:

            raise RuntimeError(
                "Unexpected number of embeddings"
            )

        self.repository.save(
            observation_id,
            self.embeddings.model,
            vectors[0],
        )