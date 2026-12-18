from celeste.memory.database import MemoryDatabase
from celeste.embeddings.repository import (
    EmbeddingRepositoryBase,
    EmbeddingSource,
)


class EmbeddingRepository(EmbeddingRepositoryBase):

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

        super().__init__(
            database,
            EmbeddingSource.EPISODIC,
        )

    def save(
        self,
        message_id: int,
        model: str,
        vector: list[float],
    ) -> None:

        self._save(
            message_id,
            model,
            vector,
        )

    def get(
        self,
        message_id: int,
        model: str,
    ) -> list[float] | None:

        return self._get(
            message_id,
            model,
        )