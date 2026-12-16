
from celeste.memory.episodic.vector_search import SemanticSearch
from celeste.memory.episodic.text_search import TextSearch


class HybridSearch:

    def __init__(
        self,
        semantic_search: SemanticSearch,
        text_search: TextSearch,
        rank_constant: int = 60,
    ) -> None:

        if rank_constant <= 0:
            raise ValueError("Rank constant must be positive")

        self.semantic_search = semantic_search
        self.text_search = text_search
        self.rank_constant = rank_constant

    def search(
        self,
        query: str,
        vector: list[float],
        model: str,
        limit: int = 5,
    ) -> list[dict]:

        if limit <= 0:
            raise ValueError("Search limit must be positive")

        candidate_limit = limit * 3

        semantic_results = self.semantic_search.search(
            vector,
            model=model,
            limit=candidate_limit,
        )

        text_results = self.text_search.search(
            query,
            limit=candidate_limit,
        )

        combined = {}

        for results in (semantic_results, text_results):

            for rank, result in enumerate(results, start=1):

                message_id = result["message_id"]

                if message_id not in combined:
                    combined[message_id] = {
                        **result,
                        "score": 0.0,
                    }

                combined[message_id]["score"] += (
                    1 / (self.rank_constant + rank)
                )

        ranked_results = sorted(
            combined.values(),
            key=lambda result: (
                result["score"],
                result["message_id"],
            ),
            reverse=True,
        )

        return ranked_results[:limit]
