from copy import deepcopy
from typing import Any

from celeste.diagnostics.redaction import redact_payload


class InferenceCapture:

    def __init__(self) -> None:

        self._events: list[dict[str, Any]] = []

    def emit(
        self,
        event: str,
        payload: dict[str, Any],
    ) -> bool:

        self._events.append(
            {
                "event": event,
                "payload": redact_payload(
                    deepcopy(payload)
                ),
            }
        )

        return True

    @property
    def events(self) -> list[dict[str, Any]]:

        return deepcopy(self._events)