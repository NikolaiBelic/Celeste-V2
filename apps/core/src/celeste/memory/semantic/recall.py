import logging

from celeste.diagnostics.context import get_user_trace

from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.query import QueryEmbedding
from celeste.memory.semantic.hybrid_search import SemanticHybridSearch
from celeste.memory.semantic.evidence_repository import EvidenceRepository
from celeste.memory.semantic.temporal_expansion import TemporalExpansion, QUERY_FLOOR
from celeste.memory.retrieval.selection import (
    EpisodicSelectionSignals, select_semantic_candidates,
)


logger = logging.getLogger(__name__)


class SemanticRecall:

    def __init__(
        self,
        embeddings: OllamaEmbeddingProvider,
        search: SemanticHybridSearch,
        evidence: EvidenceRepository,
        *,
        temporal_expansion: bool = False,
    ) -> None:

        self.embeddings = embeddings
        self.search = search
        self.evidence = evidence
        self.database = search.database
        self.temporal_expansion = TemporalExpansion(evidence) if temporal_expansion else None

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
        selection_signals: EpisodicSelectionSignals | None = None,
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

        def select_candidates(candidates, vector_scores, candidate_limit):
            # Hydrate the same RRF candidate pool used by the original top-k.
            for candidate in candidates:
                if candidate.get("users_id") != self.database.user_id:
                    raise ValueError("Memory does not belong to this user")
            evidence = self.evidence.get_messages_for_observations(
                candidate["observation_id"] for candidate in candidates
            )
            hydrated = [
                {**candidate, "evidence": evidence[candidate["observation_id"]]}
                for candidate in candidates
            ]
            selected, threshold, decisions = select_semantic_candidates(
                hydrated, vector_scores, selection_signals, candidate_limit,
            )
            if trace is not None:
                trace.emit("retrieval.semantic.selection", {
                    "policy": "adaptive_evidence", "threshold": threshold,
                    "candidates": decisions,
                    "selected_ids": [o["observation_id"] for o in selected],
                })
            return selected

        selection_options = (
            {"candidate_selector": select_candidates}
            if selection_signals is not None else {}
        )
        expansion_enabled = self.temporal_expansion is not None and selection_signals is not None
        query_scores = {}

        def observe_score(oid, score):
            if score >= QUERY_FLOOR:
                query_scores[oid] = score

        if expansion_enabled:
            selection_options["score_observer"] = observe_score

        results = self.search.search(
            query,
            vectors[0],
            model=self.embeddings.model,
            limit=limit,
            **selection_options,
        )

        for result in results:

            if result.get("users_id") != self.database.user_id:
                raise ValueError(
                    "Memory does not belong to this user"
                )

        observations = []

        for result in results:

            evidence = (result["evidence"] if selection_signals is not None
                        else self.evidence.get_messages(result["observation_id"]))

            observations.append({
                **result,
                "evidence": evidence,
            })

        if expansion_enabled:
            try:
                extra = self.temporal_expansion.expand(
                    observations, query_scores, model=self.embeddings.model,
                    dimensions=len(vectors[0]),
                )
                if extra is not None:
                    observations.append(extra)
            except Exception as error:
                # Expansion is optional; a failure must not discard the valid D selection.
                logger.exception("Temporal semantic expansion failed")
                if trace is not None:
                    trace.emit("retrieval.semantic.temporal_expansion.failed", {
                        "error_type": type(error).__name__,
                    })

        if trace is not None:

            trace.emit(
                "retrieval.semantic.completed",
                {"observations": observations},
            )

        return observations
