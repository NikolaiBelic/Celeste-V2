from dataclasses import dataclass
from typing import Any

from celeste.diagnostics.reader import TraceReader


class ReplaySourceNotFoundError(LookupError):
    pass


class InvalidReplaySourceError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ReplaySource:

    user_id: str
    run_id: str
    turn_id: str
    call_id: str

    request: dict[str, Any]
    terminal: dict[str, Any] | None

    @property
    def provider(self) -> str:
        return self.request["payload"]["provider"]

    @property
    def model(self) -> str:
        return self.request["payload"]["model"]

    @property
    def purpose(self) -> str:
        return self.request["payload"]["purpose"]


class ReplaySourceReader:

    def __init__(
        self,
        reader: TraceReader,
    ) -> None:

        self._reader = reader

    def get(
        self,
        user_id: str,
        run_id: str,
        turn_id: str,
        call_id: str,
    ) -> ReplaySource:

        for value in (run_id, turn_id, call_id):

            if (
                not isinstance(value, str)
                or not value.strip()
            ):
                raise InvalidReplaySourceError(
                    "Invalid replay source identity"
                )

        requests = []
        terminals = []

        with self._reader.snapshot(user_id) as entries:

            for entry in entries:

                record = entry.record

                if record is None:
                    continue

                if (
                    record["run_id"] != run_id
                    or record["turn_id"] != turn_id
                ):
                    continue

                payload = record["payload"]

                if payload.get("call_id") != call_id:
                    continue

                event = record["event"]

                if event == "llm.request":

                    requests.append(record)

                elif event in (
                    "llm.response",
                    "llm.error",
                    "llm.cancelled",
                ):

                    terminals.append(record)

        if not requests:

            raise ReplaySourceNotFoundError(
                "Inference request was not found"
            )

        if len(requests) != 1:

            raise InvalidReplaySourceError(
                "Duplicate inference requests"
            )

        if len(terminals) > 1:

            raise InvalidReplaySourceError(
                "Multiple inference terminal events"
            )

        request = requests[0]
        terminal = terminals[0] if terminals else None

        payload = request["payload"]

        for field in (
            "provider",
            "model",
            "purpose",
        ):

            value = payload.get(field)

            if (
                not isinstance(value, str)
                or not value.strip()
            ):

                raise InvalidReplaySourceError(
                    f"Invalid inference {field}"
                )

        if terminal is not None:

            if terminal["sequence"] <= request["sequence"]:

                raise InvalidReplaySourceError(
                    "Invalid inference event ordering"
                )

            for field in (
                "provider",
                "model",
                "purpose",
            ):

                if (
                    terminal["payload"].get(field)
                    != payload[field]
                ):

                    raise InvalidReplaySourceError(
                        f"Inconsistent inference {field}"
                    )

        return ReplaySource(
            user_id=user_id,
            run_id=run_id,
            turn_id=turn_id,
            call_id=call_id,
            request=request,
            terminal=terminal,
        )