from dataclasses import replace
from uuid import uuid4

import pytest

from celeste.config.settings import Settings

from celeste.lab.source import ReplaySource

from celeste.lab.replay import (
    ReplayResult,
    ReplayUnavailableError,
)

from celeste.lab.store import ExperimentStore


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
                "purpose": "semantic_learning",
                "messages": [
                    {
                        "role": "user",
                        "content": "Mi perra se llama Kenya.",
                    },
                ],
            },
        },
        terminal={
            "event": "llm.response",
            "payload": {
                "content": "Original observation",
            },
        },
    )


@pytest.fixture
def result(source):

    return ReplayResult(
        user_id=source.user_id,
        run_id=source.run_id,
        turn_id=source.turn_id,
        call_id=source.call_id,
        provider="ollama",
        model="qwen3.5:9b",
        purpose=source.purpose,
        status="completed",
        error_type=None,
        events=[
            {
                "event": "llm.response",
                "payload": {
                    "content": "Experimental observation",
                    "metrics": {
                        "generated_tokens": 15,
                    },
                },
            },
        ],
    )


def test_saves_and_recovers_experiment(
    settings,
    source,
    result,
):

    store = ExperimentStore(settings)

    saved = store.save(
        source,
        [result],
    )

    assert saved.path.exists()

    document = store.get(
        source.user_id,
        saved.experiment_id,
    )

    assert document["schema_version"] == 1

    assert (
        document["source"]["call_id"]
        == source.call_id
    )

    assert document["source"]["request"] == source.request

    assert document["source"]["terminal"] == source.terminal

    assert (
        document["results"][0]["model"]
        == "qwen3.5:9b"
    )

    assert (
        document["results"][0]["events"][0]["payload"][
            "metrics"
        ]["generated_tokens"]
        == 15
    )

    assert not settings.database_path.exists()
    assert not settings.memory_dir.exists()
    assert not settings.trace_dir.exists()


def test_stores_multiple_model_results(
    settings,
    source,
    result,
):

    store = ExperimentStore(settings)

    gemma_result = replace(
        result,
        model="gemma4:12b",
    )

    saved = store.save(
        source,
        [result, gemma_result],
    )

    document = store.get(
        source.user_id,
        saved.experiment_id,
    )

    assert len(document["results"]) == 2

    assert [
        item["model"]
        for item in document["results"]
    ] == [
        "qwen3.5:9b",
        "gemma4:12b",
    ]


def test_preserves_failed_results(
    settings,
    source,
    result,
):

    failed = replace(
        result,
        status="failed",
        error_type="RuntimeError",
        events=[],
    )

    store = ExperimentStore(settings)

    saved = store.save(
        source,
        [failed],
    )

    document = store.get(
        source.user_id,
        saved.experiment_id,
    )

    assert document["results"][0]["status"] == "failed"

    assert (
        document["results"][0]["error_type"]
        == "RuntimeError"
    )


def test_experiments_do_not_overwrite_each_other(
    settings,
    source,
    result,
):

    store = ExperimentStore(settings)

    first = store.save(source, [result])

    second = store.save(source, [result])

    assert first.experiment_id != second.experiment_id

    assert first.path.exists()
    assert second.path.exists()


def test_isolates_users(
    settings,
    source,
    result,
):

    store = ExperimentStore(settings)

    saved = store.save(source, [result])

    with pytest.raises(FileNotFoundError):

        store.get(
            str(uuid4()),
            saved.experiment_id,
        )


@pytest.mark.parametrize(
    "field",
    [
        "user_id",
        "run_id",
        "turn_id",
        "call_id",
        "purpose",
    ],
)
def test_rejects_mismatched_results(
    settings,
    source,
    result,
    field,
):

    invalid = replace(
        result,
        **{field: str(uuid4())},
    )

    store = ExperimentStore(settings)

    with pytest.raises(
        ValueError,
        match="does not match source",
    ):

        store.save(
            source,
            [invalid],
        )

    assert not settings.experiments_dir.exists()


def test_rejects_empty_experiment(
    settings,
    source,
):

    store = ExperimentStore(settings)

    with pytest.raises(ValueError):

        store.save(source, [])

    assert not settings.experiments_dir.exists()


@pytest.mark.parametrize(
    "identifier",
    [
        "../other-user",
        "",
        "invalid",
    ],
)
def test_rejects_invalid_identifiers(
    settings,
    identifier,
):

    store = ExperimentStore(settings)

    with pytest.raises(ValueError):

        store.get(
            identifier,
            str(uuid4()),
        )


def test_rejects_prod(tmp_path):

    settings = Settings(
        environment="prod",
        data_dir=tmp_path / "prod",
    )

    with pytest.raises(ReplayUnavailableError):

        ExperimentStore(settings)

    assert not settings.data_dir.exists()

@pytest.mark.parametrize(
    "target",
    [
        "source_user",
        "request_user",
        "terminal_user",
        "result_user",
        "result_call",
        "event_model",
        "invalid_status",
    ],
)
def test_rejects_corrupted_experiment(
    settings,
    source,
    result,
    target,
):

    import json

    from celeste.lab.validation import ExperimentIntegrityError

    store = ExperimentStore(settings)

    saved = store.save(
        source,
        [result],
    )

    document = store.get(
        source.user_id,
        saved.experiment_id,
    )

    if target == "source_user":

        document["source"]["user_id"] = str(uuid4())

    elif target == "request_user":

        document["source"]["request"]["user_id"] = str(uuid4())

    elif target == "terminal_user":

        document["source"]["terminal"]["user_id"] = str(uuid4())

    elif target == "result_user":

        document["results"][0]["user_id"] = str(uuid4())

    elif target == "result_call":

        document["results"][0]["call_id"] = str(uuid4())

    elif target == "event_model":

        document["results"][0]["events"][0]["payload"][
            "model"
        ] = "another-model"

    elif target == "invalid_status":

        document["results"][0]["status"] = "unknown"

    saved.path.write_text(
        json.dumps(document),
        encoding="utf-8",
    )

    with pytest.raises(ExperimentIntegrityError):

        store.get(
            source.user_id,
            saved.experiment_id,
        )


def test_rejects_invalid_experiment_json(
    settings,
    source,
    result,
):

    from celeste.lab.validation import ExperimentIntegrityError

    store = ExperimentStore(settings)

    saved = store.save(
        source,
        [result],
    )

    saved.path.write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ExperimentIntegrityError):

        store.get(
            source.user_id,
            saved.experiment_id,
        )