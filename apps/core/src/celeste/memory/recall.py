from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch


class MemoryRecall:

    def __init__(
        self,
        embeddings: OllamaEmbeddingProvider,
        search: SemanticSearch,
    ) -> None:
        self.embeddings = embeddings
        self.search = search

    async def recall(
        self,
        query: str,
        limit: int = 3,
    ) -> list[dict]:

        if not query.strip():
            return []

        vectors = await self.embeddings.embed([query])

        results = self.search.search(
            vectors[0],
            model=self.embeddings.model,
            limit=limit,
        )

        return sorted(
            results,
            key=lambda result: result["message_id"],
        )