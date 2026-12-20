from celeste.diagnostics.context import get_user_trace


class ContextSelector:

    def __init__(
        self,
        context_limit: int = 10,
    ) -> None:

        if context_limit < 0:
            raise ValueError(
                "Context limit must be non-negative"
            )

        self.context_limit = context_limit

    def select(
        self,
        memories: list[dict],
    ) -> list[dict]:

        if not memories:
            return []

        user_id = memories[0].get("users_id")

        if not user_id:
            raise ValueError(
                "Memory owner is required"
            )

        if any(
            memory.get("users_id") != user_id
            for memory in memories
        ):
            raise ValueError(
                "Cannot select context from different users"
            )

        selected = {}
        candidates = {}
        decisions = []

        trace = get_user_trace(user_id)

        # Conservar todos los recuerdos principales.
        for memory in memories:

            message_id = memory["message_id"]

            selected[message_id] = {
                "message_id": message_id,
                "users_id": user_id,
                "role": memory["role"],
                "content": memory["content"],
                "created_at": memory["created_at"],
                "score": memory.get("score"),
                "is_primary": True,
            }

        # Recopilar mensajes de contexto asociados.
        for rank, memory in enumerate(memories):

            context = memory.get("context", [])

            anchor_position = next(
                (
                    position
                    for position, message in enumerate(context)
                    if message["id"] == memory["message_id"]
                ),
                None,
            )

            if anchor_position is None:

                if trace is not None:

                    decisions.append({
                        "anchor_id": memory["message_id"],
                        "reason": "anchor_not_found",
                    })

                continue

            for position, message in enumerate(context):

                message_id = message["id"]

                if message_id in selected:

                    if trace is not None:

                        decisions.append({
                            "message_id": message_id,
                            "anchor_id": memory["message_id"],
                            "reason": "already_primary",
                        })

                    continue

                distance = abs(position - anchor_position)

                priority = (distance, rank)

                previous = candidates.get(message_id)

                if (
                    previous is not None
                    and previous["priority"] <= priority
                ):

                    if trace is not None:

                        decisions.append({
                            "message_id": message_id,
                            "anchor_id": memory["message_id"],
                            "priority": priority,
                            "existing_priority": previous["priority"],
                            "reason": "better_candidate_exists",
                        })

                    continue

                if trace is not None:

                    decisions.append({
                        "message_id": message_id,
                        "anchor_id": memory["message_id"],
                        "priority": priority,
                        "reason": (
                            "better_priority"
                            if previous is not None
                            else "context_candidate"
                        ),
                    })

                candidates[message_id] = {
                    "priority": priority,
                    "message": {
                        "message_id": message_id,
                        "users_id": user_id,
                        "role": message["role"],
                        "content": message["content"],
                        "created_at": message["created_at"],
                        "is_primary": False,
                    },
                }

        # Priorizar los mensajes más cercanos.
        ranked_candidates = sorted(
            candidates.values(),
            key=lambda candidate: candidate["priority"],
        )

        for candidate in ranked_candidates[:self.context_limit]:

            message = candidate["message"]

            selected[message["message_id"]] = message

        results = sorted(
            selected.values(),
            key=lambda message: message["message_id"],
        )

        if trace is not None:

            trace.emit(
                "retrieval.context.selected",
                {
                    "context_limit": self.context_limit,
                    "decisions": decisions,
                    "ranked_candidates": ranked_candidates,
                    "discarded_ids": [
                        candidate["message"]["message_id"]
                        for candidate in ranked_candidates[
                            self.context_limit:
                        ]
                    ],
                    "results": results,
                },
            )

        return results
