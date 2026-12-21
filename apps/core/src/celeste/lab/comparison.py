from asyncio import Lock
from dataclasses import dataclass

from celeste.config.settings import Settings

from celeste.config.inference import (
    ThinkingControl,
    validate_thinking,
)

from celeste.lab.replay import (
    ReplayRunner,
    ReplayResult,
    prepare_ollama_request,
)

from celeste.lab.source import ReplaySource
from celeste.lab.inspection import ExperimentInspector

from celeste.lab.store import (
    ExperimentStore,
    SavedExperiment,
)


@dataclass(frozen=True, slots=True)
class ComparisonResult:

    experiment: SavedExperiment

    results: tuple[ReplayResult, ...]

    @property
    def completed_count(self) -> int:

        return sum(
            result.status == "completed"
            for result in self.results
        )

    @property
    def failed_count(self) -> int:

        return sum(
            result.status == "failed"
            for result in self.results
        )


def validate_comparison_thinking(
    models: list[str],
    thinking_by_model,
) -> dict[str, ThinkingControl]:

    if not isinstance(thinking_by_model, dict):

        raise ValueError(
            "Expected thinking configuration by model"
        )

    if set(thinking_by_model) != set(models):

        raise ValueError(
            "Thinking configuration must match selected models"
        )

    for value in thinking_by_model.values():

        validate_thinking(value)

    return dict(thinking_by_model)


class ComparisonService:

    def __init__(
        self,
        settings: Settings,
    ) -> None:

        self._runner = ReplayRunner(settings)

        self._store = ExperimentStore(settings)
        self._inspector = ExperimentInspector(settings)

        self._lock = Lock()

    @staticmethod
    def _validate_models(
        models: list[str],
    ) -> tuple[str, ...]:

        if not isinstance(models, list) or not models:

            raise ValueError(
                "At least one comparison model is required"
            )

        for model in models:

            if (
                not isinstance(model, str)
                or not model.strip()
                or model != model.strip()
            ):

                raise ValueError(
                    "Invalid comparison model"
                )

        if len(set(models)) != len(models):

            raise ValueError(
                "Duplicate comparison models"
            )

        return tuple(models)

    @staticmethod
    def _failed_result(
        source: ReplaySource,
        model: str,
        error: Exception,
    ) -> ReplayResult:

        return ReplayResult(
            user_id=source.user_id,
            run_id=source.run_id,
            turn_id=source.turn_id,
            call_id=source.call_id,
            provider="ollama",
            model=model,
            purpose=source.purpose,
            status="failed",
            error_type=type(error).__name__,
            events=[],
        )

    def list_experiments(
        self,
        user_id: str,
        *,
        limit: int = 20,
        before_experiment_id: str | None = None,
    ) -> dict:

        return self._inspector.list_experiments(
            user_id,
            limit=limit,
            before_experiment_id=before_experiment_id,
        )

    def get_experiment(
        self,
        user_id: str,
        experiment_id: str,
    ) -> dict:

        return self._store.get(
            user_id,
            experiment_id,
        )

    async def compare(
        self,
        source: ReplaySource,
        models: list[str],
        *,
        thinking_by_model: dict[str, ThinkingControl] | None = None,
    ) -> ComparisonResult:

        selected = self._validate_models(models)

        overrides = (
            validate_comparison_thinking(
                models,
                thinking_by_model,
            )
            if thinking_by_model is not None
            else None
        )

        # Reject invalid source requests before
        # starting any model.
        prepare_ollama_request(source)

        async with self._lock:

            results = []

            for model in selected:

                try:

                    options = (
                        {"think_override": overrides[model]}
                        if overrides is not None
                        else {}
                    )

                    result = await self._runner.run(
                        source,
                        model=model,
                        **options,
                    )

                except Exception as error:

                    result = self._failed_result(
                        source,
                        model,
                        error,
                    )

                results.append(result)

            experiment = self._store.save(
                source,
                results,
            )

            return ComparisonResult(
                experiment=experiment,
                results=tuple(results),
            )
