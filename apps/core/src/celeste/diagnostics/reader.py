import json
import math

from io import BytesIO

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filelock import FileLock

from celeste.diagnostics.tracing import (
    TRACE_FILENAME,
    TRACE_SCHEMA_VERSION,
    _validate_user_id,
)


@dataclass(frozen=True, slots=True)
class TraceEntry:

    segment: str
    line_number: int

    record: dict[str, Any] | None = None

    error: str | None = None


def _parse_float(value: str) -> float:

    result = float(value)

    if not math.isfinite(result):

        raise ValueError(
            "Non-finite trace number"
        )

    return result


def _reject_constant(value: str):

    raise ValueError(
        "Invalid JSON constant"
    )


class TraceReader:

    def __init__(
        self,
        directory: Path,
    ) -> None:

        self.directory = Path(directory)

    def user_directory(
        self,
        user_id: str,
    ) -> Path:

        _validate_user_id(user_id)

        return self.directory / user_id

    @staticmethod
    def _segments(
        directory: Path,
    ) -> list[Path]:

        archives = []

        for path in directory.glob(
            "cognitive.*.jsonl"
        ):

            suffix = path.name.removeprefix(
                "cognitive."
            ).removesuffix(".jsonl")

            if (
                suffix.isascii()
                and suffix.isdigit()
            ):

                archives.append(
                    (int(suffix), path)
                )

        archives.sort(
            key=lambda item: (
                item[0],
                item[1].name,
            )
        )

        segments = [
            path
            for _, path in archives
        ]

        active = directory / TRACE_FILENAME

        if active.exists():

            segments.append(active)

        return segments

    @staticmethod
    def _validate_record(
        record: Any,
        user_id: str,
    ) -> str | None:

        if not isinstance(record, dict):

            return "invalid_record"

        if record.get("user_id") != user_id:

            return "user_mismatch"

        if (
            type(record.get("schema_version")) is not int
            or record["schema_version"] != TRACE_SCHEMA_VERSION
        ):

            return "unsupported_schema"

        for field in (
            "run_id",
            "turn_id",
            "timestamp",
            "event",
        ):

            value = record.get(field)

            if (
                not isinstance(value, str)
                or not value.strip()
            ):

                return f"invalid_{field}"

        sequence = record.get("sequence")

        if (
            type(sequence) is not int
            or sequence <= 0
        ):

            return "invalid_sequence"

        if not isinstance(
            record.get("payload"),
            dict,
        ):

            return "invalid_payload"

        return None

    def _read_segment(
        self,
        path: Path,
        user_id: str,
        data: bytes | None = None,
    ) -> Iterator[TraceEntry]:

        source = (
            BytesIO(data)
            if data is not None
            else path.open("rb")
        )

        with source as stream:

            for line_number, line in enumerate(
                stream,
                start=1,
            ):

                if not line.endswith(b"\n"):

                    yield TraceEntry(
                        segment=path.name,
                        line_number=line_number,
                        error="incomplete_line",
                    )

                    continue

                try:

                    record = json.loads(
                        line.decode("utf-8"),
                        parse_float=_parse_float,
                        parse_constant=_reject_constant,
                    )

                except (
                    UnicodeError,
                    ValueError,
                    RecursionError,
                ):

                    yield TraceEntry(
                        segment=path.name,
                        line_number=line_number,
                        error="invalid_json",
                    )

                    continue

                error = self._validate_record(
                    record,
                    user_id,
                )

                if error is not None:

                    yield TraceEntry(
                        segment=path.name,
                        line_number=line_number,
                        error=error,
                    )

                    continue

                yield TraceEntry(
                    segment=path.name,
                    line_number=line_number,
                    record=record,
                )

    def _read_segments(
        self,
        paths: list[Path],
        user_id: str,
        active_data: bytes | None,
    ) -> Iterator[TraceEntry]:

        for path in paths:

            yield from self._read_segment(
                path,
                user_id,
                data=(
                    active_data
                    if path.name == TRACE_FILENAME
                    else None
                ),
            )

    @contextmanager
    def snapshot(
        self,
        user_id: str,
    ) -> Iterator[Iterator[TraceEntry]]:

        directory = self.user_directory(
            user_id
        )

        if not directory.exists():

            yield iter(())

            return

        process_lock = FileLock(
            str(directory / "cognitive.lock"),
            timeout=5,
        )

        with process_lock:

            segments = self._segments(
                directory
            )

            active = directory / TRACE_FILENAME

            active_data = (
                active.read_bytes()
                if active.exists()
                else None
            )

        entries = self._read_segments(
            segments,
            user_id,
            active_data,
        )

        try:

            yield entries

        finally:

            entries.close()
