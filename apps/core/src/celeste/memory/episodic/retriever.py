
from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.diversity import diversify_results


class MemoryRetriever:

    def __init__(
        self,
        search: VectorSearch,
        candidate_limit: int = 50,
        question_factor: float = 0.7,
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
        self.candidate_limit = candidate_limit
        self.question_factor = question_factor

    def retrieve(
        self,
        vector: list[float],
        model: str,
        limit: int = 5,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict]:

        if limit <= 0:
            raise ValueError(
                "Result limit must be positive"
            )

        candidate_limit = max(
            self.candidate_limit,
            limit,
        )

        global_results = self.search.search(
            vector,
            model=model,
            limit=candidate_limit,
        )

        global_ranked = self._rank_candidates(
            global_results
        )

        global_unique = diversify_results(
            global_ranked,
            limit=candidate_limit,
        )

        if date_from is None and date_to is None:
            return global_unique[:limit]

        temporal_results = self.search.search(
            vector,
            model=model,
            limit=candidate_limit,
            date_from=date_from,
            date_to=date_to,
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

        def add_results(results, target_size):

            for result in results:

                if len(selected) >= target_size:
                    break

                message_id = result["message_id"]

                content_key = (
                    result["role"],
                    result["content"].strip().casefold(),
                )

                if message_id in seen_ids:
                    continue

                if content_key in seen_content:
                    continue

                seen_ids.add(message_id)
                seen_content.add(content_key)

                selected.append(result)

        temporal_limit = limit * 2 // 5

        add_results(
            temporal_unique,
            temporal_limit,
        )

        add_results(
            global_unique,
            limit,
        )

        add_results(
            temporal_unique,
            limit,
        )

        return selected

    def _rank_candidates(
        self,
        results: list[dict],
    ) -> list[dict]:

        ranked = []

        user_id = self.search.database.user_id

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

        return sorted(
            ranked,
            key=lambda result: result["adjusted_score"],
            reverse=True,
        )
