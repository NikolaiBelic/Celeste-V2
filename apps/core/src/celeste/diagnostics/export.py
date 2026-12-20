import argparse
import json
import os

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO

from celeste.config.settings import load_settings

from celeste.diagnostics.reader import (
    TraceEntry,
    TraceReader,
)


EXPORT_FILENAME = "cognitive.txt"

SEPARATOR = "=" * 80


@dataclass(frozen=True, slots=True)
class TraceExportResult:

    path: Path
    event_count: int
    issue_count: int


class TraceExporter:

    def __init__(
        self,
        reader: TraceReader,
    ) -> None:

        self.reader = reader

    @staticmethod
    def _write_header(
        stream: TextIO,
        user_id: str,
    ) -> None:

        exported_at = datetime.now(
            timezone.utc
        ).isoformat()

        stream.write(
            f"{SEPARATOR}\n"
            "CELESTE V3 - COGNITIVE TRACE EXPORT\n"
            f"{SEPARATOR}\n\n"
            f"User: {user_id}\n"
            f"Exported at: {exported_at}\n"
            "Source: persistent cognitive JSONL traces\n"
            "Order: physical segment and append order\n\n"
            "PRIVATE DIAGNOSTIC DATA\n"
            "May contain personal conversations and model inputs.\n"
            "Review before sharing.\n\n"
        )

    @staticmethod
    def _write_issue(
        stream: TextIO,
        entry: TraceEntry,
    ) -> None:

        stream.write(
            f"\n{SEPARATOR}\n"
            "TRACE INTEGRITY ISSUE\n"
            f"{SEPARATOR}\n"
            f"Segment: {entry.segment}\n"
            f"Line: {entry.line_number}\n"
            f"Error: {entry.error}\n"
            "Original data preserved in source segment.\n\n"
        )

    @staticmethod
    def _write_event(
        stream: TextIO,
        entry: TraceEntry,
    ) -> None:

        record = entry.record

        if record is None:

            raise ValueError(
                "Cannot export an invalid trace entry"
            )

        event = record["event"]

        payload = record["payload"]

        stream.write(
            f"\n{SEPARATOR}\n"
            f"{record['timestamp']} | {event}\n"
            f"{SEPARATOR}\n"
            f"Run: {record['run_id']}\n"
            f"Turn: {record['turn_id']}\n"
            f"Sequence: {record['sequence']}\n"
            f"Source: {entry.segment}:{entry.line_number}\n"
        )

        if event == "turn.started":

            message = payload.get(
                "message"
            )

            if isinstance(message, str):

                stream.write(
                    f"\nUSER MESSAGE\n\n{message}\n"
                )

        elif event == "generation.completed":

            response = payload.get(
                "response"
            )

            if isinstance(response, str):

                stream.write(
                    f"\nCELESTE RESPONSE\n\n{response}\n"
                )

        stream.write(
            "\nCOMPLETE EVENT RECORD\n\n"
        )

        stream.write(
            json.dumps(
                record,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )

        stream.write("\n")

    def export(
        self,
        user_id: str,
    ) -> TraceExportResult:

        directory = self.reader.user_directory(
            user_id
        )

        if not directory.exists():

            raise FileNotFoundError(
                "User cognitive trace directory not found"
            )

        destination = directory / EXPORT_FILENAME

        event_count = 0

        issue_count = 0

        temporary_path = None

        try:

            with self.reader.snapshot(
                user_id
            ) as entries:

                with NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    newline="\n",
                    dir=directory,
                    prefix=".cognitive-",
                    suffix=".tmp",
                    delete=False,
                ) as stream:

                    temporary_path = Path(
                        stream.name
                    )

                    self._write_header(
                        stream,
                        user_id,
                    )

                    for entry in entries:

                        if entry.error is not None:

                            issue_count += 1

                            self._write_issue(
                                stream,
                                entry,
                            )

                            continue

                        event_count += 1

                        self._write_event(
                            stream,
                            entry,
                        )

                    stream.write(
                        f"\n{SEPARATOR}\n"
                        "EXPORT SUMMARY\n"
                        f"{SEPARATOR}\n"
                        f"Events exported: {event_count}\n"
                        f"Integrity issues: {issue_count}\n"
                    )

                    stream.flush()

                    os.fsync(
                        stream.fileno()
                    )

                os.replace(
                    temporary_path,
                    destination,
                )

        finally:

            if temporary_path is not None:

                temporary_path.unlink(
                    missing_ok=True
                )

        return TraceExportResult(
            path=destination,
            event_count=event_count,
            issue_count=issue_count,
        )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Export Celeste cognitive traces"
    )

    parser.add_argument(
        "--user-id",
        required=True,
    )

    args = parser.parse_args()

    settings = load_settings()

    if not settings.is_dev:

        parser.error(
            "Cognitive trace export is only available in DEV"
        )

    exporter = TraceExporter(
        TraceReader(
            settings.trace_dir
        )
    )

    result = exporter.export(
        args.user_id
    )

    print(
        f"Exported: {result.path}"
    )

    print(
        f"Events: {result.event_count}"
    )

    print(
        f"Integrity issues: {result.issue_count}"
    )


if __name__ == "__main__":

    main()