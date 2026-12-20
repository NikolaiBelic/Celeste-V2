import os

from uuid import uuid4

import pytest

from celeste.config.settings import Settings

from celeste.lab.source import ReplaySource
from celeste.lab.replay import ReplayResult
from celeste.lab.store import ExperimentStore
from celeste.lab.inspection import ExperimentInspector


@pytest.fixture
def settings(tmp_path):

    return Settings(
        environment="dev",
        data_dir=tmp_path / "dev",
    )


@pytest.fixture
def user_id():

    return str(uuid4())


def save_experiment(
    settings,
    user_id,
    model="gemma4:12b",
):

    source = ReplaySource(
        user_id=user_id,
        run_id=str(uuid4()),
        turn_id=str(uuid4()),
        call_id=str(uuid4()),
        request={
            "payload": {
                "provider": "ollama",
                "model": "qwen3.5:9b",
                "purpose": "query_planning",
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

    result = ReplayResult(
        user_id=user_id,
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

    return ExperimentStore(settings).save(
        source,
        [result],
    )


def test_empty_experiments(
    settings,
    user_id,
):

    page = ExperimentInspector(
        settings
    ).list_experiments(user_id)

    assert page == {
        "user_id": user_id,
        "total_count": 0,
        "experiments": [],
        "next_before_experiment_id": None,
    }

    assert not settings.experiments_dir.exists()


def test_experiment_summary(
    settings,
    user_id,
):

    saved = save_experiment(
        settings,
        user_id,
    )

    page = ExperimentInspector(
        settings
    ).list_experiments(user_id)

    summary = page["experiments"][0]

    assert summary["experiment_id"] == saved.experiment_id

    assert summary["original_model"] == "qwen3.5:9b"

    assert summary["purpose"] == "query_planning"

    assert summary["user_message"] == "¿Qué recuerdas sobre mí?"

    assert summary["completed_count"] == 1

    assert summary["failed_count"] == 0

    assert summary["models"][0]["model"] == "gemma4:12b"

    assert "events" not in summary["models"][0]


def test_experiments_are_isolated_by_user(
    settings,
    user_id,
):

    save_experiment(
        settings,
        user_id,
    )

    other_user = str(uuid4())

    page = ExperimentInspector(
        settings
    ).list_experiments(other_user)

    assert page["total_count"] == 0


def test_paginates_newest_first(
    settings,
    user_id,
):

    experiments = []

    for index in range(3):

        saved = save_experiment(
            settings,
            user_id,
        )

        timestamp = 1_800_000_000 + index

        os.utime(
            saved.path,
            (timestamp, timestamp),
        )

        experiments.append(saved)

    inspector = ExperimentInspector(settings)

    first_page = inspector.list_experiments(
        user_id,
        limit=2,
    )

    assert [
        item["experiment_id"]
        for item in first_page["experiments"]
    ] == [
        experiments[2].experiment_id,
        experiments[1].experiment_id,
    ]

    assert first_page["total_count"] == 3

    second_page = inspector.list_experiments(
        user_id,
        limit=2,
        before_experiment_id=(
            first_page["next_before_experiment_id"]
        ),
    )

    assert [
        item["experiment_id"]
        for item in second_page["experiments"]
    ] == [
        experiments[0].experiment_id,
    ]

    assert (
        second_page["next_before_experiment_id"]
        is None
    )


@pytest.mark.parametrize(
    "limit",
    [0, -1, 51, True, "20"],
)
def test_rejects_invalid_limit(
    settings,
    user_id,
    limit,
):

    with pytest.raises(ValueError):

        ExperimentInspector(
            settings
        ).list_experiments(
            user_id,
            limit=limit,
        )


def test_rejects_unknown_cursor(
    settings,
    user_id,
):

    with pytest.raises(FileNotFoundError):

        ExperimentInspector(
            settings
        ).list_experiments(
            user_id,
            before_experiment_id=str(uuid4()),
        )


def test_ignores_incomplete_experiments(
    settings,
    user_id,
):

    directory = (
        settings.experiments_dir
        / user_id
        / str(uuid4())
    )

    directory.mkdir(
        parents=True
    )

    page = ExperimentInspector(
        settings
    ).list_experiments(user_id)

    assert page["total_count"] == 0