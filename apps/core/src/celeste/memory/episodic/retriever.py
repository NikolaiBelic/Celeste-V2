from celeste.diagnostics.context import get_user_trace

from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.hybrid_search import HybridSearch
from celeste.memory.episodic.diversity import diversify_results


class MemoryRetriever:

    def __init__(
        self,
        search: VectorSearch,
        candidate_limit: int = 50,
        question_factor: float = 0.7,
        *,
        hybrid_search: HybridSearch | None = None,
    ) -> None:

        if candidate_limit <= 0:
            raise ValueError(
                "Candidate limit must be positive"
            )

        if not 0 < question_factor <= 1:
            raise ValueError(
                "Question factor must be between 0 and 1"
            )

        self.search = search
        self.hybrid_search = hybrid_search
        self.candidate_limit = candidate_limit
        self.question_factor = question_factor

        self._validate_components()

    def _validate_components(self) -> None:

        if self.hybrid_search is None:
            return

        vector_database = self.search.database
        hybrid_database = self.hybrid_search.database

        if (
            vector_database.user_id != hybrid_database.user_id
            or vector_database.path != hybrid_database.path
        ):
            raise ValueError(
                "Retrieval components must use "
                "the same memory database"
            )

    def _search_candidates(
        self,
        vector: list[float],
        model: str,
        limit: int,
        query: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        vector_scores: dict[int, float] | None = None,
    ) -> list[dict]:

        filters = {}

        if date_from is not None or date_to is not None:

            filters["date_from"] = date_from
            filters["date_to"] = date_to

        if self.hybrid_search is not None:

            if query is None or not query.strip():
                raise ValueError(
                    "Query is required for hybrid retrieval"
                )

            if vector_scores is not None:
                filters["vector_scores"] = vector_scores

            return self.hybrid_search.search(
                query,
                vector,
                model=model,
                limit=limit,
                **filters,
            )

        return self.search.search(
            vector,
            model=model,
            limit=limit,
            **filters,
        )

    def retrieve(
        self,
        vector: list[float],
        model: str,
        limit: int = 5,
        date_from: str | None = None,
        date_to: str | None = None,
        *,
        query: str | None = None,
        vector_scores: dict[int, float] | None = None,
    ) -> list[dict]:

        if limit <= 0:
            raise ValueError(
                "Result limit must be positive"
            )

        self._validate_components()

        candidate_limit = max(
            self.candidate_limit,
            limit,
        )

        trace = get_user_trace(
            self.search.database.user_id
        )

        signal_options = {"vector_scores": vector_scores} if vector_scores is not None else {}

        global_results = self._search_candidates(
            vector,
            model=model,
            limit=candidate_limit,
            query=query,
            **signal_options,
        )

        global_ranked = self._rank_candidates(
            global_results
        )

        global_unique = diversify_results(
            global_ranked,
            limit=candidate_limit,
        )

        if date_from is None and date_to is None:

            selected = global_unique[:limit]

            if trace is not None:

                trace.emit(
                    "retrieval.episodic.selected",
                    {
                        "strategy": "global",
                        "limit": limit,
                        "selected_ids": [
                            result["message_id"]
                            for result in selected
                        ],
                        "discarded_ids": [
                            result["message_id"]
                            for result in global_unique[limit:]
                        ],
                    },
                )

            return selected

        temporal_results = self._search_candidates(
            vector,
            model=model,
            limit=candidate_limit,
            query=query,
            date_from=date_from,
            date_to=date_to,
            **signal_options,
        )

        temporal_ranked = self._rank_candidates(
            temporal_results
        )

        temporal_unique = diversify_results(
            temporal_ranked,
            limit=candidate_limit,
        )

        selected = []
        seen_ids = set()
        seen_content = set()

        decisions = []

        def add_results(results, target_size, phase):

            for result in results:

                if len(selected) >= target_size:

                    if trace is not None:

                        decisions.append({
                            "phase": phase,
                            "reason": "target_reached",
                            "target_size": target_size,
                        })

                    break

                message_id = result["message_id"]

                content_key = (
                    result["role"],
                    result["content"].strip().casefold(),
                )

                if message_id in seen_ids:

                    if trace is not None:

                        decisions.append({
                            "phase": phase,
                            "message_id": message_id,
                            "reason": "duplicate_id",
                        })

                    continue

                if content_key in seen_content:

                    if trace is not None:

                        decisions.append({
                            "phase": phase,
                            "message_id": message_id,
                            "reason": "duplicate_content",
                        })

                    continue

                seen_ids.add(message_id)
                seen_content.add(content_key)
                selected.append(result)

                if trace is not None:

                    decisions.append({
                        "phase": phase,
                        "message_id": message_id,
                        "reason": "selected",
                    })

        temporal_limit = max(
            1,
            limit * 2 // 5,
        )

        add_results(
            temporal_unique,
            temporal_limit,
            "temporal_initial",
        )

        add_results(
            global_unique,
            limit,
            "global",
        )

        add_results(
            temporal_unique,
            limit,
            "temporal_remaining",
        )

        if trace is not None:

            trace.emit(
                "retrieval.episodic.selected",
                {
                    "strategy": "temporal_and_global",
                    "date_from": date_from,
                    "date_to": date_to,
                    "limit": limit,
                    "temporal_limit": temporal_limit,
                    "global_ids": [
                        result["message_id"]
                        for result in global_unique
                    ],
                    "temporal_ids": [
                        result["message_id"]
                        for result in temporal_unique
                    ],
                    "selected_ids": [
                        result["message_id"]
                        for result in selected
                    ],
                    "decisions": decisions,
                },
            )

        return selected

    def _rank_candidates(
        self,
        results: list[dict],
    ) -> list[dict]:

        ranked = []
        adjustments = []

        user_id = self.search.database.user_id

        trace = get_user_trace(user_id)

        for result in results:

            if result.get("users_id") != user_id:
                raise ValueError(
                    "Memory does not belong to this user"
                )

            content = result["content"].strip()

            is_question = (
                content.startswith("¿")
                and content.endswith("?")
            )

            adjusted_score = result["score"]

            if is_question:
                adjusted_score *= self.question_factor

            ranked.append({
                **result,
                "adjusted_score": adjusted_score,
            })

            if trace is not None:

                adjustments.append({
                    "message_id": result["message_id"],
                    "original_score": result["score"],
                    "adjusted_score": adjusted_score,
                    "is_question": is_question,
                })

        ranked_results = sorted(
            ranked,
            key=lambda result: result["adjusted_score"],
            reverse=True,
        )

        if trace is not None:

            trace.emit(
                "retrieval.episodic.ranked",
                {
                    "question_factor": self.question_factor,
                    "adjustments": adjustments,
                    "ranked_ids": [
                        result["message_id"]
                        for result in ranked_results
                    ],
                },
            )

        return ranked_results
