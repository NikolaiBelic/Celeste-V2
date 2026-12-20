from typing import Any

from celeste.config.settings import Settings

from celeste.lab.store import (
    ExperimentStore,
    EXPERIMENT_FILENAME,
    validate_identifier,
)


MAX_EXPERIMENT_PAGE_SIZE = 50


class ExperimentInspector:

    def __init__(
        self,
        settings: Settings,
    ) -> None:

        self._store = ExperimentStore(settings)

        self._directory = settings.experiments_dir

    @staticmethod
    def _summarize(
        document: dict[str, Any],
    ) -> dict[str, Any]:

        source = document["source"]

        payload = source["request"]["payload"]

        results = document["results"]

        messages = payload.get("messages", [])

        user_message = next(
            (
                message["content"]
                for message in reversed(messages)
                if message["role"] == "user"
            ),
            None,
        )

        return {
            "experiment_id": document["experiment_id"],
            "saved_at": document["saved_at"],
            "run_id": source["run_id"],
            "turn_id": source["turn_id"],
            "call_id": source["call_id"],
            "original_model": payload["model"],
            "purpose": payload["purpose"],
            "user_message": user_message,
            "models": [
                {
                    "provider": result["provider"],
                    "model": result["model"],
                    "status": result["status"],
                    "error_type": result["error_type"],
                }
                for result in results
            ],
            "completed_count": sum(
                result["status"] == "completed"
                for result in results
            ),
            "failed_count": sum(
                result["status"] == "failed"
                for result in results
            ),
        }

    def list_experiments(
        self,
        user_id: str,
        *,
        limit: int = 20,
        before_experiment_id: str | None = None,
    ) -> dict[str, Any]:

        validate_identifier(user_id)

        if (
            type(limit) is not int
            or not 1 <= limit <= MAX_EXPERIMENT_PAGE_SIZE
        ):

            raise ValueError(
                "Invalid experiment page size"
            )

        if before_experiment_id is not None:

            validate_identifier(
                before_experiment_id
            )

        directory = self._directory / user_id

        candidates = []

        if directory.exists():

            for entry in directory.iterdir():

                if (
                    not entry.is_dir()
                    or entry.is_symlink()
                ):

                    continue

                try:

                    validate_identifier(
                        entry.name
                    )

                except ValueError:

                    continue

                path = entry / EXPERIMENT_FILENAME

                if (
                    not path.is_file()
                    or path.is_symlink()
                ):

                    continue

                candidates.append(
                    (
                        path.stat().st_mtime_ns,
                        entry.name,
                    )
                )

        candidates.sort(reverse=True)

        identifiers = [
            identifier
            for _, identifier in candidates
        ]

        total_count = len(identifiers)

        start = 0

        if before_experiment_id is not None:

            try:

                start = (
                    identifiers.index(
                        before_experiment_id
                    ) + 1
                )

            except ValueError as error:

                raise FileNotFoundError(
                    "Experiment cursor was not found"
                ) from error

        selected = identifiers[
            start:start + limit
        ]

        summaries = [
            self._summarize(
                self._store.get(
                    user_id,
                    identifier,
                )
            )
            for identifier in selected
        ]

        has_more = (
            start + len(selected)
            < total_count
        )

        return {
            "user_id": user_id,
            "total_count": total_count,
            "experiments": summaries,
            "next_before_experiment_id": (
                selected[-1]
                if has_more and selected
                else None
            ),
        }