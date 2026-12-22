from celeste.diagnostics.context import get_user_trace

import logging

from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.query import QueryEmbedding
from celeste.memory.retrieval.selection import EpisodicSelectionSignals
from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.hybrid_search import HybridSearch
from celeste.memory.retrieval.planner import QueryPlanner
from celeste.memory.episodic.retriever import MemoryRetriever
from celeste.memory.episodic.context_expander import ContextExpander
from celeste.memory.episodic.context_selector import ContextSelector


logger = logging.getLogger(__name__)


class MemoryRecall:

    def __init__(
        self,
        embeddings: OllamaEmbeddingProvider,
        search: VectorSearch,
        hybrid_search: HybridSearch | None = None,
        planner: QueryPlanner | None = None,
        retriever: MemoryRetriever | None = None,
        context_expander: ContextExpander | None = None,
        context_selector: ContextSelector | None = None,
    ) -> None:

        self.embeddings = embeddings
        self.search = search
        self.database = search.database

        self.hybrid_search = hybrid_search
        self.planner = planner
        self.retriever = retriever
        self.context_expander = context_expander
        self.context_selector = context_selector

    def _validate_components(self) -> None:

        databases = [self.search.database]

        if self.hybrid_search is not None:

            databases.append(
                self.hybrid_search.database
            )

        if self.retriever is not None:

            databases.append(
                self.retriever.search.database
            )

        if self.context_expander is not None:

            databases.append(
                self.context_expander.repository.database
            )

        for database in databases:

            if (
                database.user_id != self.database.user_id
                or database.path != self.database.path
            ):

                raise ValueError(
                    "Recall components must use "
                    "the same memory database"
                )

        if (
            self.retriever is not None
            and self.hybrid_search is not None
        ):

            raise ValueError(
                "Hybrid search must be configured "
                "inside the memory retriever"
            )

    def _validate_results(
        self,
        results: list[dict],
    ) -> None:

        user_id = self.database.user_id

        for result in results:

            if result.get("users_id") != user_id:

                raise ValueError(
                    "Memory does not belong to this user"
                )

    async def recall(
        self,
        query: str,
        limit: int = 3,
        *,
        query_embedding: QueryEmbedding | None = None,
        selection_signals: EpisodicSelectionSignals | None = None,
    ) -> list[dict]:

        if not query.strip():
            return []

        self._validate_components()

        trace = get_user_trace(
            self.database.user_id
        )

        planned_query = query

        date_from = None
        date_to = None

        if self.planner is not None:

            plan = await self.planner.plan(query)

            date_from = plan.date_from
            date_to = plan.date_to

            if trace is not None:

                planned_query = getattr(
                    plan,
                    "query",
                    query,
                )

        if trace is not None:

            trace.emit(
                "retrieval.episodic.started",
                {
                    "original_query": query,
                    "planned_query": planned_query,
                    "effective_query": query,
                    "limit": limit,
                    "date_from": date_from,
                    "date_to": date_to,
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

        temporal_filters = {}

        if date_from is not None:
            temporal_filters["date_from"] = date_from

        if date_to is not None:
            temporal_filters["date_to"] = date_to

        signal_options = (
            {"vector_scores": selection_signals.vector_scores}
            if selection_signals is not None else {}
        )

        if self.retriever is not None:

            results = self.retriever.retrieve(
                vectors[0],
                model=self.embeddings.model,
                limit=limit,
                date_from=date_from,
                date_to=date_to,
                query=query,
                **signal_options,
            )

        elif self.hybrid_search is not None:

            results = self.hybrid_search.search(
                query,
                vectors[0],
                model=self.embeddings.model,
                limit=limit,
                **temporal_filters,
                **signal_options,
            )

        else:

            results = self.search.search(
                vectors[0],
                model=self.embeddings.model,
                limit=limit,
                **temporal_filters,
            )

        self._validate_results(results)

        if selection_signals is not None:
            selection_signals.primary_ranks = {
                result["message_id"]: rank
                for rank, result in enumerate(results, 1)
                if result["role"] == "user"
            }

        if (
            results
            and self.context_expander is not None
            and self.context_selector is not None
        ):

            try:

                expanded = self.context_expander.expand(
                    results
                )

                self._validate_results(expanded)

                selected = self.context_selector.select(
                    expanded
                )

                self._validate_results(selected)

                results = selected

            except ValueError:
                raise

            except Exception as error:

                if trace is not None:

                    trace.emit(
                        "retrieval.context.failed",
                        {
                            "error_type": type(error).__name__,
                        },
                    )

                logger.exception(
                    "Memory context expansion failed"
                )

        recalled = sorted(
            results,
            key=lambda result: result["message_id"],
        )

        if trace is not None:

            trace.emit(
                "retrieval.episodic.completed",
                {"results": recalled},
            )

        return recalled
