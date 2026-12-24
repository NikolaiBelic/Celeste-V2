from collections.abc import Callable
from math import isfinite
from uuid import uuid4
from celeste.diagnostics.context import get_user_trace


class HybridSearchBase:

    def __init__(
        self,
        vector_search,
        text_search,
        rank_constant: int = 60,
        *,
        result_id_key: str,
        result_label: str,
        vector_weight: float = 1.0,
        text_weight: float = 1.0,
    ) -> None:

        if rank_constant <= 0:
            raise ValueError(
                "Rank constant must be positive"
            )

        for weight in (vector_weight, text_weight):

            if (
                type(weight) not in (int, float)
                or weight <= 0
                or not isfinite(weight)
            ):

                raise ValueError("RRF weights must be positive finite numbers")

        vector_database = vector_search.database
        text_database = text_search.database

        if (
            vector_database.user_id != text_database.user_id
            or vector_database.path != text_database.path
        ):
            raise ValueError(
                "Search components must use "
                "the same memory database"
            )

        self.database = vector_database
        self.vector_search = vector_search
        self.text_search = text_search
        self.rank_constant = rank_constant
        self.vector_weight = vector_weight
        self.text_weight = text_weight

        self.result_id_key = result_id_key
        self.result_label = result_label

    def search(
        self,
        query: str,
        vector: list[float],
        model: str,
        limit: int = 5,
        date_from: str | None = None,
        date_to: str | None = None,
        *,
        vector_scores: dict[int, float] | None = None,
        score_observer: Callable[[int, float], None] | None = None,
        candidate_selector: Callable[[list[dict], dict[int, float], int], list[dict]] | None = None,
    ) -> list[dict]:

        if limit <= 0:
            raise ValueError(
                "Search limit must be positive"
            )

        candidate_limit = limit * 3

        trace = get_user_trace(
            self.database.user_id
        )

        search_id = str(uuid4()) if trace else None

        if trace is not None:

            trace.emit(
                "retrieval.hybrid.started",
                {
                    "search_id": search_id,
                    "source": self.result_id_key,
                    "query": query,
                    "model": model,
                    "limit": limit,
                    "candidate_limit": candidate_limit,
                    "rank_constant": self.rank_constant,
                    "vector_weight": self.vector_weight,
                    "text_weight": self.text_weight,
                    "date_from": date_from,
                    "date_to": date_to,
                },
            )

        temporal_filters = {}

        if date_from is not None:

            temporal_filters["date_from"] = date_from

        if date_to is not None:

            temporal_filters["date_to"] = date_to

        score_options = {"score_observer": score_observer} if score_observer is not None else {}
        vector_results = self.vector_search.search(
            vector,
            model=model,
            limit=candidate_limit,
            **temporal_filters,
            **score_options,
        )

        text_results = self.text_search.search(
            query,
            limit=candidate_limit,
            **temporal_filters,
        )

        combined = {}

        for results, weight in (
            (vector_results, self.vector_weight),
            (text_results, self.text_weight),
        ):

            for rank, result in enumerate(
                results,
                start=1,
            ):

                if result["users_id"] != self.database.user_id:

                    raise RuntimeError(
                        f"Search returned {self.result_label} "
                        "belonging to another user"
                    )

                result_id = result[self.result_id_key]

                if result_id not in combined:

                    combined[result_id] = {
                        **result,
                        "score": 0.0,
                    }

                combined[result_id]["score"] += (
                    weight / (self.rank_constant + rank)
                )

        ranked_results = sorted(
            combined.values(),
            key=lambda result: (
                result["score"],
                result[self.result_id_key],
            ),
            reverse=True,
        )

        raw_scores = {
            result[self.result_id_key]: result["score"]
            for result in vector_results
        }
        if vector_scores is not None:
            for result_id, score in raw_scores.items():
                vector_scores[result_id] = max(vector_scores.get(result_id, -1.0), score)

        selected = (
            candidate_selector(ranked_results, raw_scores, limit)
            if candidate_selector is not None else ranked_results[:limit]
        )
        selected_ids = {result[self.result_id_key] for result in selected}

        if trace is not None:

            def ranking(results):

                return [
                    {
                        "id": result[self.result_id_key],
                        "rank": rank,
                        "score": result["score"],
                    }
                    for rank, result in enumerate(
                        results,
                        start=1,
                    )
                ]

            trace.emit(
                "retrieval.hybrid.completed",
                {
                    "search_id": search_id,
                    "source": self.result_id_key,
                    "vector_ranking": ranking(vector_results),
                    "text_ranking": ranking(text_results),
                    "rrf_ranking": ranking(ranked_results),
                    "selected_ids": [
                        result[self.result_id_key]
                        for result in selected
                    ],
                    "discarded_ids": [
                        result[self.result_id_key]
                        for result in ranked_results
                        if result[self.result_id_key] not in selected_ids
                    ],
                },
            )

        return selected
