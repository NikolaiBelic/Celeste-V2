import json
import os

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import UUID, uuid4

from celeste.config.settings import Settings

from celeste.diagnostics.redaction import redact_payload

from celeste.lab.replay import (
    ReplayResult,
    ReplayUnavailableError,
)

from celeste.lab.source import ReplaySource

from celeste.lab.validation import (
    validate_experiment,
    ExperimentIntegrityError,
)


EXPERIMENT_SCHEMA_VERSION = 1

EXPERIMENT_FILENAME = "experiment.json"


def validate_identifier(value: str) -> None:

    if not isinstance(value, str):

        raise ValueError(
            "Invalid experiment identifier"
        )

    try:

        identifier = UUID(value)

    except ValueError as error:

        raise ValueError(
            "Invalid experiment identifier"
        ) from error

    if (
        identifier.version != 4
        or str(identifier) != value
    ):

        raise ValueError(
            "Identifier must be a canonical UUID v4"
        )


@dataclass(frozen=True, slots=True)
class SavedExperiment:

    experiment_id: str
    user_id: str
    path: Path


class ExperimentStore:

    def __init__(
        self,
        settings: Settings,
    ) -> None:

        if not settings.is_dev:

            raise ReplayUnavailableError(
                "Experiment storage is only available in DEV"
            )

        self._directory = settings.experiments_dir

    def save(
        self,
        source: ReplaySource,
        results: list[ReplayResult],
    ) -> SavedExperiment:

        validate_identifier(source.user_id)

        if not results:

            raise ValueError(
                "Experiment must contain at least one result"
            )

        for result in results:

            if (
                result.user_id != source.user_id
                or result.run_id != source.run_id
                or result.turn_id != source.turn_id
                or result.call_id != source.call_id
                or result.purpose != source.purpose
            ):

                raise ValueError(
                    "Experiment result does not match source"
                )

        experiment_id = str(uuid4())

        document = {
            "schema_version": EXPERIMENT_SCHEMA_VERSION,
            "experiment_id": experiment_id,
            "user_id": source.user_id,
            "saved_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "source": asdict(source),
            "results": [
                asdict(result)
                for result in results
            ],
        }

        validate_experiment(
            document,
            source.user_id,
            experiment_id,
        )

        data = (
            json.dumps(
                redact_payload(document),
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            ) + "\n"
        ).encode("utf-8")

        directory = (
            self._directory
            / source.user_id
            / experiment_id
        )

        directory.mkdir(
            parents=True,
            exist_ok=False,
        )

        destination = directory / EXPERIMENT_FILENAME

        temporary_path = None

        try:

            with NamedTemporaryFile(
                mode="wb",
                dir=directory,
                delete=False,
            ) as stream:

                temporary_path = Path(stream.name)

                stream.write(data)
                stream.flush()

                os.fsync(stream.fileno())

            os.replace(
                temporary_path,
                destination,
            )

        except BaseException:

            if temporary_path is not None:

                temporary_path.unlink(
                    missing_ok=True
                )

            directory.rmdir()

            raise

        return SavedExperiment(
            experiment_id=experiment_id,
            user_id=source.user_id,
            path=destination,
        )

    def get(
        self,
        user_id: str,
        experiment_id: str,
    ) -> dict[str, Any]:

        validate_identifier(user_id)
        validate_identifier(experiment_id)

        path = (
            self._directory
            / user_id
            / experiment_id
            / EXPERIMENT_FILENAME
        )

        try:

            document = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            # Reject non-finite numeric values.
            json.dumps(
                document,
                allow_nan=False,
            )

        except (
            UnicodeError,
            ValueError,
            RecursionError,
        ) as error:

            raise ExperimentIntegrityError(
                "Invalid experiment file"
            ) from error

        validate_experiment(
            document,
            user_id,
            experiment_id,
        )

        return document
