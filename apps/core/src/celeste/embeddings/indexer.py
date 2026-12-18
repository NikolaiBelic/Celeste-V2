from celeste.embeddings.ollama import OllamaEmbeddingProvider


class EmbeddingIndexerBase:

    def __init__(
        self,
        embeddings: OllamaEmbeddingProvider,
        repository,
    ) -> None:

        self.embeddings = embeddings
        self.repository = repository

    async def _index(
        self,
        item_id: int,
        content: str,
    ) -> None:

        existing = self.repository.get(
            item_id,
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
            item_id,
            self.embeddings.model,
            vectors[0],
        )