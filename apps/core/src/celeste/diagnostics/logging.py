import logging
import sys
import time

from pathlib import Path

from filelock import FileLock, Timeout

from celeste.config.settings import Settings

from celeste.diagnostics.redaction import (
    redact_log_text,
)


TECHNICAL_LOG_FILENAME = "celeste.log"


class SafeLogFormatter(logging.Formatter):

    converter = time.gmtime

    def format(
        self,
        record: logging.LogRecord,
    ) -> str:

        return redact_log_text(
            super().format(record)
        )


class TechnicalLogHandler(logging.Handler):

    def __init__(
        self,
        path: Path,
    ) -> None:

        super().__init__()

        self.path = Path(path)

    def emit(
        self,
        record: logging.LogRecord,
    ) -> None:

        try:

            message = self.format(record)

            self.path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            process_lock = FileLock(
                str(self.path) + ".lock",
                timeout=1,
            )

            with process_lock:

                with self.path.open(
                    "a",
                    encoding="utf-8",
                    errors="backslashreplace",
                    newline="\n",
                ) as stream:

                    stream.write(
                        message + "\n"
                    )

        except (
            OSError,
            Timeout,
            UnicodeError,
            ValueError,
            TypeError,
        ) as error:

            # Logging must not interrupt the core.
            # Do not print the original record here.

            try:

                sys.stderr.write(
                    "[Celeste] Technical log write failed: "
                    f"{type(error).__name__}\n"
                )

            except (OSError, ValueError):

                pass


def configure_logging(
    settings: Settings,
) -> None:

    formatter = SafeLogFormatter(
        fmt=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )

    console = logging.StreamHandler(
        sys.stderr
    )

    console.setFormatter(formatter)

    technical_file = TechnicalLogHandler(
        settings.log_dir
        / TECHNICAL_LOG_FILENAME
    )

    technical_file.setFormatter(formatter)

    logging.basicConfig(
        level=logging.WARNING,
        handlers=[
            console,
            technical_file,
        ],
        force=True,
    )

    logging.getLogger(
        "celeste"
    ).setLevel(
        settings.log_level
    )