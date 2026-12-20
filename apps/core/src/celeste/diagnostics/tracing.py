import json
import logging
import os

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import UUID, uuid4

from filelock import FileLock, Timeout

from celeste.diagnostics.redaction import redact_payload


logger = logging.getLogger(__name__)


TRACE_SCHEMA_VERSION = 1

DEFAULT_SEGMENT_BYTES = 16 * 1024 * 1024

TRACE_FILENAME = "cognitive.jsonl"


def _validate_user_id(user_id: str) -> None:

    if not isinstance(user_id, str):

        raise ValueError(
            "Invalid trace user ID"
        )

    try:

        identifier = UUID(user_id)

    except ValueError as error:

        raise ValueError(
            "Invalid trace user ID"
        ) from error

    if (
        identifier.version != 4
        or str(identifier) != user_id
    ):

        raise ValueError(
            "Trace user ID must be a canonical UUID v4"
        )


@dataclass(frozen=True, slots=True)
class TurnTrace:

    recorder: "TraceRecorder"
    user_id: str
    turn_id: str

    def __post_init__(self) -> None:

        _validate_user_id(self.user_id)

    def emit(
        self,
        event: str,
        payload: dict[str, Any],
    ) -> bool:

        return self.recorder._emit(
            user_id=self.user_id,
            turn_id=self.turn_id,
            event=event,
            payload=payload,
        )


class TraceRecorder:

    def __init__(
        self,
        directory: Path,
        *,
        max_segment_bytes: int = DEFAULT_SEGMENT_BYTES,
    ) -> None:

        if (
            type(max_segment_bytes) is not int
            or max_segment_bytes <= 0
        ):

            raise ValueError(
                "Invalid trace segment size"
            )

        self.directory = Path(directory)

        self.max_segment_bytes = max_segment_bytes

        self._run_id = str(uuid4())

        self._sequence = 0

        self._failed_events = 0

        self._lock = Lock()

    @property
    def run_id(self) -> str:

        return self._run_id

    @property
    def failed_events(self) -> int:

        with self._lock:

            return self._failed_events

    def start_turn(
        self,
        user_id: str,
    ) -> TurnTrace:

        return TurnTrace(
            recorder=self,
            user_id=user_id,
            turn_id=str(uuid4()),
        )

    @staticmethod
    def _rotate(
        active_path: Path,
    ) -> None:

        directory = active_path.parent

        numbers = []

        for path in directory.glob(
            "cognitive.*.jsonl"
        ):

            suffix = path.name.removeprefix(
                "cognitive."
            ).removesuffix(".jsonl")

            if suffix.isascii() and suffix.isdigit():

                numbers.append(int(suffix))

        next_number = max(
            numbers,
            default=0,
        ) + 1

        archive = directory / (
            f"cognitive.{next_number:06d}.jsonl"
        )

        active_path.rename(archive)

    @staticmethod
    def _has_incomplete_line(
        path: Path,
    ) -> bool:

        if path.stat().st_size == 0:

            return False

        with path.open("rb") as stream:

            stream.seek(-1, os.SEEK_END)

            return stream.read(1) != b"\n"

    def _append(
        self,
        user_id: str,
        line: bytes,
    ) -> None:

        _validate_user_id(user_id)

        directory = self.directory / user_id

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        active_path = directory / TRACE_FILENAME

        process_lock = FileLock(
            str(directory / "cognitive.lock"),
            timeout=1,
        )

        with process_lock:

            if active_path.exists():

                size = active_path.stat().st_size

                incomplete = (
                    self._has_incomplete_line(
                        active_path
                    )
                )

                exceeds_limit = (
                    size > 0
                    and size + len(line)
                        > self.max_segment_bytes
                )

                if incomplete or exceeds_limit:

                    self._rotate(active_path)

            with active_path.open("ab") as stream:

                stream.write(line)

                stream.flush()

                os.fsync(stream.fileno())

    def _emit(
        self,
        *,
        user_id: str,
        turn_id: str,
        event: str,
        payload: dict[str, Any],
    ) -> bool:

        with self._lock:

            self._sequence += 1

            record = {
                "schema_version": TRACE_SCHEMA_VERSION,
                "run_id": self.run_id,
                "turn_id": turn_id,
                "user_id": user_id,
                "sequence": self._sequence,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "event": event,
                "payload": payload,
            }

            try:

                if (
                    not isinstance(event, str)
                    or not event.strip()
                ):

                    raise ValueError(
                        "Invalid trace event"
                    )

                if not isinstance(payload, dict):

                    raise ValueError(
                        "Trace payload must be a dictionary"
                    )

                record["payload"] = redact_payload(
                    payload
                )

                line = (
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    ) + "\n"
                ).encode("utf-8")

            except (
                TypeError,
                ValueError,
                OverflowError,
                RecursionError,
                UnicodeError,
            ) as error:

                self._failed_events += 1

                logger.error(
                    "Trace serialization failed: %s",
                    type(error).__name__,
                )

                return False

            try:

                self._append(
                    user_id,
                    line,
                )

            except (
                OSError,
                Timeout,
                ValueError,
            ) as error:

                self._failed_events += 1

                logger.error(
                    "Trace persistence failed: %s",
                    type(error).__name__,
                )

                return False

            return True