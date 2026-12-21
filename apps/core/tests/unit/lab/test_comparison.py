import asyncio

from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from celeste.config.settings import Settings

from celeste.lab.source import (
    ReplaySource,
    InvalidReplaySourceError,
)

from celeste.lab.replay import (
    ReplayResult,
    ReplayUnavailableError,
)

from celeste.lab.store import ExperimentStore
from celeste.lab.comparison import ComparisonService


@pytest.fixture
def settings(tmp_path):

    return Settings(
        environment="dev",
        data_dir=tmp_path / "dev",
    )


@pytest.fixture
def source():

    return ReplaySource(
        user_id=str(uuid4()),
        run_id=str(uuid4()),
        turn_id=str(uuid4()),
        call_id=str(uuid4()),
        request={
            "payload": {
                "provider": "ollama",
                "model": "gemma4:12b",
                "purpose": "query_planning",
                "think": False,
                "options": {
                    "temperature": 0.7,
                    "num_ctx": 8192,
                },
                "messages": [
                    {
                        "role": "user",
                        "content": "¿Qué recuerdas sobre mí?",
                    },
                ],
            },
        },
        terminal=None,
    )


def result_for(
    source,
    model,
):

    return ReplayResult(
        user_id=source.user_id,
        run_id=source.run_id,
        turn_id=source.turn_id,
        call_id=source.call_id,
        provider="ollama",
        model=model,
        purpose=source.purpose,
        status="completed",
        error_type=None,
        events=[],
    )


@pytest.fixture
def runner(monkeypatch):

    runner = Mock()

    runner.run = AsyncMock(
        side_effect=lambda source, model: result_for(
            source,
            model,
        )
    )

    monkeypatch.setattr(
        "celeste.lab.comparison.ReplayRunner",
        Mock(return_value=runner),
    )

    return runner


@pytest.mark.asyncio
async def test_compares_and_saves_models(
    settings,
    source,
    runner,
):

    service = ComparisonService(settings)

    models = [
        "gemma4:12b",
        "qwen3.5:9b",
        "gpt-oss:20b",
    ]

    comparison = await service.compare(
        source,
        models,
    )

    assert comparison.completed_count == 3
    assert comparison.failed_count == 0

    assert [
        result.model
        for result in comparison.results
    ] == models

    document = ExperimentStore(settings).get(
        source.user_id,
        comparison.experiment.experiment_id,
    )

    assert len(document["results"]) == 3

    assert runner.run.await_count == 3


@pytest.mark.asyncio
async def test_models_execute_sequentially(
    settings,
    source,
    runner,
):

    active = 0

    execution_order = []

    async def execute(source, model):

        nonlocal active

        active += 1

        assert active == 1

        execution_order.append(
            ("start", model)
        )

        await asyncio.sleep(0)

        execution_order.append(
            ("end", model)
        )

        active -= 1

        return result_for(
            source,
            model,
        )

    runner.run.side_effect = execute

    await ComparisonService(settings).compare(
        source,
        [
            "gemma4:12b",
            "qwen3.5:9b",
        ],
    )

    assert execution_order == [
        ("start", "gemma4:12b"),
        ("end", "gemma4:12b"),
        ("start", "qwen3.5:9b"),
        ("end", "qwen3.5:9b"),
    ]


@pytest.mark.asyncio
async def test_continues_after_model_failure(
    settings,
    source,
    runner,
):

    async def execute(source, model):

        if model == "missing-model":

            raise ReplayUnavailableError(
                "Model unavailable"
            )

        return result_for(
            source,
            model,
        )

    runner.run.side_effect = execute

    comparison = await ComparisonService(
        settings
    ).compare(
        source,
        [
            "missing-model",
            "gemma4:12b",
        ],
    )

    assert comparison.completed_count == 1
    assert comparison.failed_count == 1

    assert comparison.results[0].status == "failed"

    assert (
        comparison.results[0].error_type
        == "ReplayUnavailableError"
    )

    assert comparison.experiment.path.exists()


@pytest.mark.parametrize(
    "models",
    [
        [],
        [""],
        [" "],
        [" gemma4:12b"],
        ["gemma4:12b", "gemma4:12b"],
        [123],
        "gemma4:12b",
    ],
)
@pytest.mark.asyncio
async def test_rejects_invalid_models(
    settings,
    source,
    runner,
    models,
):

    service = ComparisonService(settings)

    with pytest.raises(ValueError):

        await service.compare(
            source,
            models,
        )

    runner.run.assert_not_awaited()

    assert not settings.experiments_dir.exists()


@pytest.mark.asyncio
async def test_rejects_invalid_source_before_execution(
    settings,
    source,
    runner,
):

    source.request["payload"]["provider"] = "gemini"

    service = ComparisonService(settings)

    with pytest.raises(InvalidReplaySourceError):

        await service.compare(
            source,
            ["gemma4:12b"],
        )

    runner.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancellation_stops_comparison(
    settings,
    source,
    runner,
):

    runner.run.side_effect = asyncio.CancelledError()

    service = ComparisonService(settings)

    with pytest.raises(asyncio.CancelledError):

        await service.compare(
            source,
            [
                "gemma4:12b",
                "qwen3.5:9b",
            ],
        )

    assert runner.run.await_count == 1


def test_rejects_prod(tmp_path):

    settings = Settings(
        environment="prod",
        data_dir=tmp_path / "prod",
    )

    with pytest.raises(ReplayUnavailableError):

        ComparisonService(settings)


@pytest.mark.asyncio
async def test_compares_explicit_thinking(
    settings,
    source,
    runner,
):

    def execute(source, model, think_override):

        return result_for(source, model)

    runner.run.side_effect = execute

    comparison = await ComparisonService(settings).compare(
        source,
        ["gemma4:12b", "gpt-oss:20b"],
        thinking_by_model={
            "gemma4:12b": False,
            "gpt-oss:20b": "low",
        },
    )

    assert comparison.completed_count == 2

    assert [
        call.kwargs["think_override"]
        for call in runner.run.await_args_list
    ] == [False, "low"]


@pytest.mark.parametrize(
    "thinking",
    [
        {},
        {"gemma4:12b": 1},
        {"gemma4:12b": "invalid"},
        {"gemma4:12b": False, "unknown": None},
    ],
)
@pytest.mark.asyncio
async def test_rejects_invalid_thinking_mapping(
    settings,
    source,
    runner,
    thinking,
):

    with pytest.raises(ValueError):

        await ComparisonService(settings).compare(
            source,
            ["gemma4:12b"],
            thinking_by_model=thinking,
        )

    runner.run.assert_not_awaited()
