
from celeste.embeddings.search import SemanticSearch
from celeste.memory.diversity import diversify_results


class MemoryRetriever:

    def __init__(
        self,
        search: SemanticSearch,
        candidate_limit: int = 50,
    ) -> None:

        if candidate_limit <= 0:
            raise ValueError(
                "Candidate limit must be positive"
            )

        self.search = search
        self.candidate_limit = candidate_limit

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

        global_unique = diversify_results(
            global_results,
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

        temporal_unique = diversify_results(
            temporal_results,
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
