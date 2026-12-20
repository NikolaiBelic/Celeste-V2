from celeste.diagnostics.context import get_user_trace

from celeste.memory.episodic.repository import EpisodicRepository


class ContextExpander:

    def __init__(
        self,
        repository: EpisodicRepository,
        before: int = 2,
        after: int = 2,
    ) -> None:

        if before < 0 or after < 0:
            raise ValueError(
                "Context limits must be non-negative"
            )

        self.repository = repository
        self.before = before
        self.after = after

    def expand(
        self,
        memories: list[dict],
    ) -> list[dict]:

        if not memories:
            return []

        user_id = self.repository.database.user_id

        for memory in memories:

            if memory.get("users_id") != user_id:
                raise ValueError(
                    "Memory does not belong to this user"
                )

        expanded = []

        for memory in memories:

            context = self.repository.get_message_context(
                memory["message_id"],
                before=self.before,
                after=self.after,
            )

            expanded.append({
                **memory,
                "context": context,
            })

        trace = get_user_trace(user_id)

        if trace is not None:

            trace.emit(
                "retrieval.context.expanded",
                {
                    "before": self.before,
                    "after": self.after,
                    "anchors": expanded,
                },
            )

        return expanded
