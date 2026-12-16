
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

        selected = {}
        candidates = {}

        # Conservar todos los recuerdos principales.
        for memory in memories:

            message_id = memory["message_id"]

            selected[message_id] = {
                "message_id": message_id,
                "conversation_id": memory["conversation_id"],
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
                continue

            for position, message in enumerate(context):

                message_id = message["id"]

                if message_id in selected:
                    continue

                distance = abs(position - anchor_position)

                priority = (distance, rank)

                previous = candidates.get(message_id)

                if (
                    previous is not None
                    and previous["priority"] <= priority
                ):
                    continue

                candidates[message_id] = {
                    "priority": priority,
                    "message": {
                        "message_id": message_id,
                        "conversation_id": message["conversation_id"],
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

        return sorted(
            selected.values(),
            key=lambda message: message["message_id"],
        )
