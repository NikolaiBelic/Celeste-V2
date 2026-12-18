from celeste.memory.database import MemoryDatabase
from celeste.embeddings.repository import (
    EmbeddingRepositoryBase,
    EmbeddingSource,
)


class SemanticEmbeddingRepository(EmbeddingRepositoryBase):

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

        super().__init__(
            database,
            EmbeddingSource.SEMANTIC,
        )

    def save(
        self,
        observation_id: int,
        model: str,
        vector: list[float],
    ) -> None:

        self._save(
            observation_id,
            model,
            vector,
        )

    def get(
        self,
        observation_id: int,
        model: str,
    ) -> list[float] | None:

        return self._get(
            observation_id,
            model,
        )