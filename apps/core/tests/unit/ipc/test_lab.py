from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from celeste.application.runtime import (
    NoActiveUserError,
    SessionMismatchError,
    LabPermissionError,
)

from celeste.ipc.application import create_application_server

from celeste.lab.comparison import ComparisonResult
from celeste.lab.replay import ReplayUnavailableError
from celeste.lab.source import ReplaySourceNotFoundError
from celeste.lab.store import SavedExperiment


USER = str(uuid4())
RUN = str(uuid4())
TURN = str(uuid4())
CALL = str(uuid4())
EXPERIMENT = str(uuid4())


def run_params():

    return {
        "user_id": USER,
        "run_id": RUN,
        "turn_id": TURN,
        "call_id": CALL,
        "models": ["gemma4:12b"],
    }


@pytest.fixture
def runtime():

    runtime = Mock()

    runtime.close = AsyncMock()

    runtime.run_comparison = AsyncMock(
        return_value=ComparisonResult(
            experiment=SavedExperiment(
                experiment_id=EXPERIMENT,
                user_id=USER,
                path=Path("experiment.json"),
            ),
            results=(
                Mock(status="completed"),
            ),
        )
    )

    runtime.get_experiment = AsyncMock(
        return_value={
            "schema_version": 1,
            "experiment_id": EXPERIMENT,
            "user_id": USER,
            "results": [],
        }
    )

    return runtime


async def call(
    runtime,
    method,
    params,
):

    server = create_application_server(runtime)

    try:

        response, should_shutdown = (
            await server.handle_request(
                {
                    "id": "test",
                    "method": method,
                    "params": params,
                }
            )
        )

        assert not should_shutdown

        return response

    finally:

        await server.close()


@pytest.mark.asyncio
async def test_runs_experiment(runtime):

    response = await call(
        runtime,
        "lab.experiments.run",
        run_params(),
    )

    assert response["result"] == {
        "user_id": USER,
        "experiment_id": EXPERIMENT,
        "completed_count": 1,
        "failed_count": 0,
    }

    runtime.run_comparison.assert_awaited_once_with(
        expected_user_id=USER,
        run_id=RUN,
        turn_id=TURN,
        call_id=CALL,
        models=["gemma4:12b"],
    )


@pytest.mark.asyncio
async def test_gets_experiment(runtime):

    response = await call(
        runtime,
        "lab.experiments.get",
        {
            "user_id": USER,
            "experiment_id": EXPERIMENT,
        },
    )

    assert (
        response["result"]["experiment_id"]
        == EXPERIMENT
    )

    runtime.get_experiment.assert_awaited_once_with(
        expected_user_id=USER,
        experiment_id=EXPERIMENT,
    )


@pytest.mark.parametrize(
    "models",
    [
        [],
        [""],
        [" "],
        [" gemma4:12b"],
        ["gemma4:12b", "gemma4:12b"],
        [123],
        [{"model": "gemma4:12b"}],
        "gemma4:12b",
        None,
    ],
)
@pytest.mark.asyncio
async def test_rejects_invalid_models(
    runtime,
    models,
):

    params = run_params()

    params["models"] = models

    response = await call(
        runtime,
        "lab.experiments.run",
        params,
    )

    assert response["error"]["code"] == "INVALID_PARAMS"

    runtime.run_comparison.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_frontend_supplied_prompt(runtime):

    params = run_params()

    params["messages"] = [
        {
            "role": "user",
            "content": "Unexpected prompt",
        },
    ]

    response = await call(
        runtime,
        "lab.experiments.run",
        params,
    )

    assert response["error"]["code"] == "INVALID_PARAMS"

    runtime.run_comparison.assert_not_awaited()


@pytest.mark.parametrize(
    "field",
    [
        "user_id",
        "run_id",
        "turn_id",
        "call_id",
    ],
)
@pytest.mark.asyncio
async def test_rejects_missing_identity(
    runtime,
    field,
):

    params = run_params()

    del params[field]

    response = await call(
        runtime,
        "lab.experiments.run",
        params,
    )

    assert response["error"]["code"] == "INVALID_PARAMS"


@pytest.mark.parametrize(
    ("exception", "code"),
    [
        (NoActiveUserError, "NO_ACTIVE_USER"),
        (SessionMismatchError, "SESSION_MISMATCH"),
        (LabPermissionError, "FORBIDDEN"),
        (ReplayUnavailableError, "LAB_UNAVAILABLE"),
        (ReplaySourceNotFoundError, "NOT_FOUND"),
        (ValueError, "INVALID_PARAMS"),
    ],
)
@pytest.mark.asyncio
async def test_maps_experiment_errors(
    runtime,
    exception,
    code,
):

    runtime.run_comparison.side_effect = exception(
        "Request failed"
    )

    response = await call(
        runtime,
        "lab.experiments.run",
        run_params(),
    )

    assert response["error"]["code"] == code


@pytest.mark.asyncio
async def test_missing_experiment(runtime):

    runtime.get_experiment.side_effect = FileNotFoundError()

    response = await call(
        runtime,
        "lab.experiments.get",
        {
            "user_id": USER,
            "experiment_id": EXPERIMENT,
        },
    )

    assert response["error"]["code"] == "NOT_FOUND"


@pytest.mark.asyncio
async def test_forbidden_experiment_access(runtime):

    runtime.get_experiment.side_effect = LabPermissionError(
        "Administrator required"
    )

    response = await call(
        runtime,
        "lab.experiments.get",
        {
            "user_id": USER,
            "experiment_id": EXPERIMENT,
        },
    )

    assert response["error"]["code"] == "FORBIDDEN"

@pytest.mark.asyncio
async def test_lists_experiments(runtime):

    runtime.list_experiments = AsyncMock(
        return_value={
            "user_id": USER,
            "total_count": 0,
            "experiments": [],
            "next_before_experiment_id": None,
        }
    )

    response = await call(
        runtime,
        "lab.experiments.list",
        {
            "user_id": USER,
            "limit": 20,
            "before_experiment_id": None,
        },
    )

    assert response["result"]["total_count"] == 0

    runtime.list_experiments.assert_awaited_once_with(
        expected_user_id=USER,
        limit=20,
        before_experiment_id=None,
    )


@pytest.mark.asyncio
async def test_forbidden_experiment_listing(runtime):

    runtime.list_experiments = AsyncMock(
        side_effect=LabPermissionError(
            "Administrator required"
        )
    )

    response = await call(
        runtime,
        "lab.experiments.list",
        {
            "user_id": USER,
            "limit": 20,
            "before_experiment_id": None,
        },
    )

    assert response["error"]["code"] == "FORBIDDEN"


@pytest.mark.asyncio
async def test_maps_experiment_integrity_error(runtime):

    from celeste.lab.validation import ExperimentIntegrityError

    runtime.get_experiment.side_effect = (
        ExperimentIntegrityError(
            "Invalid document"
        )
    )

    response = await call(
        runtime,
        "lab.experiments.get",
        {
            "user_id": USER,
            "experiment_id": EXPERIMENT,
        },
    )

    assert (
        response["error"]["code"]
        == "EXPERIMENT_INVALID"
    )


@pytest.mark.asyncio
async def test_passes_explicit_thinking(runtime):

    params = run_params()

    params["thinking_by_model"] = {
        "gemma4:12b": False,
    }

    response = await call(
        runtime,
        "lab.experiments.run",
        params,
    )

    assert "result" in response

    runtime.run_comparison.assert_awaited_once_with(
        expected_user_id=USER,
        run_id=RUN,
        turn_id=TURN,
        call_id=CALL,
        models=["gemma4:12b"],
        thinking_by_model={"gemma4:12b": False},
    )


@pytest.mark.parametrize(
    "thinking",
    [
        None,
        [],
        {},
        {"gemma4:12b": 1},
        {"gemma4:12b": "invalid"},
    ],
)
@pytest.mark.asyncio
async def test_rejects_invalid_thinking_params(
    runtime,
    thinking,
):

    params = run_params()

    params["thinking_by_model"] = thinking

    response = await call(
        runtime,
        "lab.experiments.run",
        params,
    )

    assert response["error"]["code"] == "INVALID_PARAMS"

    runtime.run_comparison.assert_not_awaited()
