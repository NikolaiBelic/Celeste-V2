from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.indexer import EmbeddingIndexerBase
from celeste.memory.semantic.embedding_repository import (
    SemanticEmbeddingRepository,
)


class SemanticIndexer(EmbeddingIndexerBase):

    def __init__(
        self,
        embeddings: OllamaEmbeddingProvider,
        repository: SemanticEmbeddingRepository,
    ) -> None:

        super().__init__(
            embeddings,
            repository,
        )

    async def index(
        self,
        observation_id: int,
        content: str,
    ) -> None:

        if not content.strip():

            raise ValueError(
                "Observation content cannot be empty"
            )

        await self._index(
            observation_id,
            content,
        )