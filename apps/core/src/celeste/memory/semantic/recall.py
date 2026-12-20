from celeste.diagnostics.context import get_user_trace

from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.query import QueryEmbedding
from celeste.memory.semantic.hybrid_search import SemanticHybridSearch
from celeste.memory.semantic.evidence_repository import EvidenceRepository


class SemanticRecall:

    def __init__(
        self,
        embeddings: OllamaEmbeddingProvider,
        search: SemanticHybridSearch,
        evidence: EvidenceRepository,
    ) -> None:

        self.embeddings = embeddings
        self.search = search
        self.evidence = evidence
        self.database = search.database

        self._validate_components()

    def _validate_components(self) -> None:

        for database in (
            self.search.database,
            self.evidence.database,
        ):

            if (
                database.user_id != self.database.user_id
                or database.path != self.database.path
            ):
                raise ValueError(
                    "Recall components must use "
                    "the same memory database"
                )

    async def recall(
        self,
        query: str,
        limit: int = 5,
        *,
        query_embedding: QueryEmbedding | None = None,
    ) -> list[dict]:

        if limit <= 0:
            raise ValueError(
                "Recall limit must be positive"
            )

        if not query.strip():
            return []

        self._validate_components()

        trace = get_user_trace(
            self.database.user_id
        )

        if trace is not None:

            trace.emit(
                "retrieval.semantic.started",
                {
                    "query": query,
                    "limit": limit,
                    "model": self.embeddings.model,
                },
            )

        if query_embedding is not None:

            vectors = [
                await query_embedding.resolve(
                    self.embeddings,
                    query,
                )
            ]

        else:

            vectors = await self.embeddings.embed(
                [query]
            )

        if len(vectors) != 1 or not vectors[0]:
            raise RuntimeError(
                "Unexpected query embedding"
            )

        results = self.search.search(
            query,
            vectors[0],
            model=self.embeddings.model,
            limit=limit,
        )

        for result in results:

            if result.get("users_id") != self.database.user_id:
                raise ValueError(
                    "Memory does not belong to this user"
                )

        observations = []

        for result in results:

            evidence = self.evidence.get_messages(
                result["observation_id"]
            )

            observations.append({
                **result,
                "evidence": evidence,
            })

        if trace is not None:

            trace.emit(
                "retrieval.semantic.completed",
                {"observations": observations},
            )

        return observations
