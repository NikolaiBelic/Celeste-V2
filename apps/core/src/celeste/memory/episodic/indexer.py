from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.indexer import EmbeddingIndexerBase
from celeste.memory.episodic.embedding_repository import EmbeddingRepository


class MemoryIndexer(EmbeddingIndexerBase):

    def __init__(
        self,
        embeddings: OllamaEmbeddingProvider,
        repository: EmbeddingRepository,
    ) -> None:

        super().__init__(
            embeddings,
            repository,
        )

    async def index(
        self,
        message_id: int,
        content: str,
    ) -> None:

        if not content.strip():

            return

        await self._index(
            message_id,
            content,
        )