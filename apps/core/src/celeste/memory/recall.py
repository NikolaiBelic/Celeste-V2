
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch
from celeste.memory.hybrid_search import HybridSearch
from celeste.memory.planner import QueryPlanner
from celeste.memory.retriever import MemoryRetriever


class MemoryRecall:

    def __init__(
        self,
        embeddings: OllamaEmbeddingProvider,
        search: SemanticSearch,
        hybrid_search: HybridSearch | None = None,
        planner: QueryPlanner | None = None,
        retriever: MemoryRetriever | None = None,
    ) -> None:

        self.embeddings = embeddings
        self.search = search
        self.hybrid_search = hybrid_search
        self.planner = planner
        self.retriever = retriever

    async def recall(
        self,
        query: str,
        limit: int = 3,
    ) -> list[dict]:

        if not query.strip():
            return []

        date_from = None
        date_to = None

        if self.planner is not None:

            plan = await self.planner.plan(query)

            date_from = plan.date_from
            date_to = plan.date_to

        vectors = await self.embeddings.embed([query])

        if self.retriever is not None:

            results = self.retriever.retrieve(
                vectors[0],
                model=self.embeddings.model,
                limit=limit,
                date_from=date_from,
                date_to=date_to,
            )

        elif self.hybrid_search is not None:

            results = self.hybrid_search.search(
                query,
                vectors[0],
                model=self.embeddings.model,
                limit=limit,
            )

        else:

            results = self.search.search(
                vectors[0],
                model=self.embeddings.model,
                limit=limit,
            )

        return sorted(
            results,
            key=lambda result: result["message_id"],
        )
