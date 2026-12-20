from dataclasses import dataclass
from typing import Any
from uuid import UUID

from celeste.diagnostics.reader import TraceReader


MAX_TURN_PAGE_SIZE = 100

MAX_EVENT_PAGE_SIZE = 20

MAX_MESSAGE_PREVIEW = 300

MAX_EVENT_CURSOR = 2**53 - 1


def _validate_limit(
    limit: int,
    maximum: int,
) -> None:

    if (
        type(limit) is not int
        or not 1 <= limit <= maximum
    ):

        raise ValueError(
            f"Limit must be between 1 and {maximum}"
        )


def _validate_turn_id(
    turn_id: str,
) -> None:

    if not isinstance(turn_id, str):

        raise ValueError(
            "Invalid turn ID"
        )

    try:

        identifier = UUID(turn_id)

    except ValueError as error:

        raise ValueError(
            "Invalid turn ID"
        ) from error

    if (
        identifier.version != 4
        or str(identifier) != turn_id
    ):

        raise ValueError(
            "Invalid turn ID"
        )


def _optional_message_id(
    value: Any,
) -> int | None:

    if (
        type(value) is int
        and value > 0
    ):

        return value

    return None


@dataclass(slots=True)
class CognitiveTurnSummary:

    turn_id: str
    run_id: str
    first_event_at: str

    started_at: str | None = None

    message_preview: str | None = None

    status: str = "incomplete"

    learning_status: str = "unknown"

    user_message_id: int | None = None

    assistant_message_id: int | None = None

    event_count: int = 0

    duration_ms: float | None = None

    error_type: str | None = None


@dataclass(frozen=True, slots=True)
class CognitiveTurnPage:

    user_id: str

    total: int

    turns: tuple[CognitiveTurnSummary, ...]

    next_before_turn_id: str | None

    integrity_issues: int


@dataclass(frozen=True, slots=True)
class CognitiveEvent:

    index: int

    record: dict[str, Any]


@dataclass(frozen=True, slots=True)
class CognitiveEventPage:

    user_id: str

    turn_id: str

    total: int

    events: tuple[CognitiveEvent, ...]

    next_after_index: int | None

    integrity_issues: int


class CognitiveInspector:

    def __init__(
        self,
        reader: TraceReader,
        user_id: str,
    ) -> None:

        self.reader = reader

        self.reader.user_directory(user_id)

        self.user_id = user_id

    @staticmethod
    def _apply_event(
        summary: CognitiveTurnSummary,
        record: dict[str, Any],
    ) -> None:

        summary.event_count += 1

        event = record["event"]

        payload = record["payload"]

        if event == "turn.started":

            summary.started_at = record[
                "timestamp"
            ]

            message = payload.get(
                "message"
            )

            if isinstance(message, str):

                summary.message_preview = message[
                    :MAX_MESSAGE_PREVIEW
                ]

        elif event == "episodic.persisted":

            summary.user_message_id = (
                _optional_message_id(
                    payload.get(
                        "user_message_id"
                    )
                )
            )

            summary.assistant_message_id = (
                _optional_message_id(
                    payload.get(
                        "assistant_message_id"
                    )
                )
            )

        elif event in (
            "turn.completed",
            "turn.failed",
            "turn.cancelled",
        ):

            summary.status = event.removeprefix(
                "turn."
            )

            duration = payload.get(
                "duration_ms"
            )

            if (
                type(duration) in (int, float)
                and duration >= 0
            ):

                summary.duration_ms = duration

            error_type = payload.get(
                "error_type"
            )

            if isinstance(error_type, str):

                summary.error_type = error_type

        elif event in (
            "learning.scheduled",
            "learning.started",
        ):

            summary.learning_status = "pending"

        elif event == "learning.disabled":

            summary.learning_status = "disabled"

        elif event == "learning.completed":

            outcome = payload.get(
                "outcome"
            )

            if outcome in (
                "LEARNED",
                "SKIPPED",
            ):

                summary.learning_status = (
                    outcome.lower()
                )

            else:

                summary.learning_status = (
                    "completed"
                )

        elif event == "learning.failed":

            summary.learning_status = "failed"

        elif event == "learning.cancelled":

            summary.learning_status = "cancelled"

    def list_turns(
        self,
        *,
        limit: int = 20,
        before_turn_id: str | None = None,
    ) -> CognitiveTurnPage:

        _validate_limit(
            limit,
            MAX_TURN_PAGE_SIZE,
        )

        if before_turn_id is not None:

            _validate_turn_id(
                before_turn_id
            )

        summaries = {}

        integrity_issues = 0

        with self.reader.snapshot(
            self.user_id
        ) as entries:

            for entry in entries:

                if entry.record is None:

                    integrity_issues += 1

                    continue

                record = entry.record

                turn_id = record["turn_id"]

                summary = summaries.get(
                    turn_id
                )

                if summary is None:

                    summary = CognitiveTurnSummary(
                        turn_id=turn_id,
                        run_id=record["run_id"],
                        first_event_at=record[
                            "timestamp"
                        ],
                    )

                    summaries[turn_id] = (
                        summary
                    )

                elif (
                    summary.run_id
                    != record["run_id"]
                ):

                    integrity_issues += 1

                    continue

                self._apply_event(
                    summary,
                    record,
                )

        turns = list(
            reversed(
                summaries.values()
            )
        )

        total = len(turns)

        if before_turn_id is not None:

            for index, turn in enumerate(turns):

                if turn.turn_id == before_turn_id:

                    turns = turns[index + 1:]

                    break

            else:

                raise LookupError(
                    "Cognitive turn cursor not found"
                )

        has_more = len(turns) > limit

        page = turns[:limit]

        return CognitiveTurnPage(
            user_id=self.user_id,
            total=total,
            turns=tuple(page),
            next_before_turn_id=(
                page[-1].turn_id
                if has_more
                else None
            ),
            integrity_issues=integrity_issues,
        )

    def get_turn(
        self,
        turn_id: str,
        *,
        limit: int = 10,
        after_index: int = 0,
    ) -> CognitiveEventPage:

        _validate_turn_id(turn_id)

        _validate_limit(
            limit,
            MAX_EVENT_PAGE_SIZE,
        )

        if (
            type(after_index) is not int
            or not 0 <= after_index <= MAX_EVENT_CURSOR
        ):

            raise ValueError(
                "Invalid event cursor"
            )

        events = []

        total = 0

        run_id = None

        integrity_issues = 0

        with self.reader.snapshot(
            self.user_id
        ) as entries:

            for entry in entries:

                if entry.record is None:

                    integrity_issues += 1

                    continue

                record = entry.record

                if record["turn_id"] != turn_id:

                    continue

                if run_id is None:

                    run_id = record["run_id"]

                elif run_id != record["run_id"]:

                    integrity_issues += 1

                    continue

                total += 1

                if (
                    total > after_index
                    and len(events) < limit
                ):

                    events.append(
                        CognitiveEvent(
                            index=total,
                            record=record,
                        )
                    )

        if total == 0:

            raise LookupError(
                "Cognitive turn not found"
            )

        if after_index > total:

            raise ValueError(
                "Event cursor exceeds turn size"
            )

        has_more = (
            after_index + len(events)
            < total
        )

        return CognitiveEventPage(
            user_id=self.user_id,
            turn_id=turn_id,
            total=total,
            events=tuple(events),
            next_after_index=(
                events[-1].index
                if has_more
                else None
            ),
            integrity_issues=integrity_issues,
        )