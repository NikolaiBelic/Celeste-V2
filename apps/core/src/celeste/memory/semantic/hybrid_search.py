from celeste.memory.semantic.vector_search import SemanticVectorSearch
from celeste.memory.semantic.text_search import SemanticTextSearch


class SemanticHybridSearch:

    def __init__(
        self,
        vector_search: SemanticVectorSearch,
        text_search: SemanticTextSearch,
        rank_constant: int = 60,
    ) -> None:

        if rank_constant <= 0:
            raise ValueError(
                "Rank constant must be positive"
            )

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

    def search(
        self,
        query: str,
        vector: list[float],
        model: str,
        limit: int = 5,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict]:

        if limit <= 0:
            raise ValueError(
                "Search limit must be positive"
            )

        candidate_limit = limit * 3

        temporal_filters = {}

        if date_from is not None:
            temporal_filters["date_from"] = date_from

        if date_to is not None:
            temporal_filters["date_to"] = date_to

        vector_results = self.vector_search.search(
            vector,
            model=model,
            limit=candidate_limit,
            **temporal_filters,
        )

        text_results = self.text_search.search(
            query,
            limit=candidate_limit,
            **temporal_filters,
        )

        combined = {}

        for results in (
            vector_results,
            text_results,
        ):

            for rank, result in enumerate(
                results,
                start=1,
            ):

                if result["users_id"] != self.database.user_id:
                    raise RuntimeError(
                        "Search returned an observation "
                        "belonging to another user"
                    )

                observation_id = result["observation_id"]

                if observation_id not in combined:

                    combined[observation_id] = {
                        **result,
                        "score": 0.0,
                    }

                combined[observation_id]["score"] += (
                    1 / (self.rank_constant + rank)
                )

        ranked_results = sorted(
            combined.values(),
            key=lambda result: (
                result["score"],
                result["observation_id"],
            ),
            reverse=True,
        )

        return ranked_results[:limit]