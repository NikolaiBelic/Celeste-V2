from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.memory.episodic.embedding_repository import EmbeddingRepository


class MemoryIndexer:

    def __init__(
        self,
        embeddings: OllamaEmbeddingProvider,
        repository: EmbeddingRepository,
    ) -> None:

        self.embeddings = embeddings
        self.repository = repository

    async def index(
        self,
        message_id: int,
        content: str,
    ) -> None:

        if not content.strip():
            return

        existing = self.repository.get(
            message_id,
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
            message_id,
            self.embeddings.model,
            vectors[0],
        )