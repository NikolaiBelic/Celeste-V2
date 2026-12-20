import json

from uuid import uuid4

import pytest

from celeste.diagnostics.reader import TraceReader

from celeste.lab.source import (
    ReplaySourceReader,
    ReplaySourceNotFoundError,
    InvalidReplaySourceError,
)


USER = str(uuid4())
OTHER_USER = str(uuid4())

RUN = str(uuid4())
TURN = str(uuid4())
CALL = str(uuid4())


def event(
    name,
    sequence,
    *,
    user_id=USER,
    run_id=RUN,
    turn_id=TURN,
    call_id=CALL,
    **payload,
):

    return {
        "schema_version": 1,
        "user_id": user_id,
        "run_id": run_id,
        "turn_id": turn_id,
        "sequence": sequence,
        "timestamp": "2026-12-20T20:00:00+00:00",
        "event": name,
        "payload": {
            "call_id": call_id,
            "provider": "ollama",
            "model": "gemma4:12b",
            "purpose": "semantic_learning",
            **payload,
        },
    }


def write_events(
    directory,
    *records,
    user_id=USER,
    filename="cognitive.jsonl",
):

    user_directory = directory / user_id

    user_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = user_directory / filename

    path.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


@pytest.fixture
def reader(tmp_path):

    return ReplaySourceReader(
        TraceReader(tmp_path)
    )


def test_recovers_original_inference(
    tmp_path,
    reader,
):

    request = event(
        "llm.request",
        1,
        messages=[
            {
                "role": "user",
                "content": "Mi perra se llama Kenya.",
            },
        ],
        options={
            "temperature": 0.0,
            "num_ctx": 8192,
        },
    )

    response = event(
        "llm.response",
        2,
        content="El usuario tiene una perra llamada Kenya.",
    )

    write_events(
        tmp_path,
        request,
        response,
    )

    source = reader.get(
        USER, RUN, TURN, CALL
    )

    assert source.request == request
    assert source.terminal == response

    assert source.provider == "ollama"
    assert source.model == "gemma4:12b"
    assert source.purpose == "semantic_learning"


@pytest.mark.parametrize(
    "terminal_event",
    [
        "llm.response",
        "llm.error",
        "llm.cancelled",
    ],
)
def test_recovers_terminal_events(
    tmp_path,
    reader,
    terminal_event,
):

    write_events(
        tmp_path,
        event("llm.request", 1),
        event(terminal_event, 2),
    )

    source = reader.get(
        USER, RUN, TURN, CALL
    )

    assert source.terminal["event"] == terminal_event


def test_recovers_request_without_terminal(
    tmp_path,
    reader,
):

    write_events(
        tmp_path,
        event("llm.request", 1),
    )

    source = reader.get(
        USER, RUN, TURN, CALL
    )

    assert source.terminal is None


def test_reads_across_rotated_segments(
    tmp_path,
    reader,
):

    write_events(
        tmp_path,
        event("llm.request", 1),
        filename="cognitive.1.jsonl",
    )

    write_events(
        tmp_path,
        event("llm.response", 2),
    )

    source = reader.get(
        USER, RUN, TURN, CALL
    )

    assert source.request["sequence"] == 1
    assert source.terminal["sequence"] == 2


def test_does_not_read_another_user(
    tmp_path,
    reader,
):

    write_events(
        tmp_path,
        event("llm.request", 1),
    )

    with pytest.raises(ReplaySourceNotFoundError):

        reader.get(
            OTHER_USER, RUN, TURN, CALL
        )


@pytest.mark.parametrize(
    "identity",
    [
        (str(uuid4()), TURN, CALL),
        (RUN, str(uuid4()), CALL),
        (RUN, TURN, str(uuid4())),
    ],
)
def test_rejects_nonmatching_identity(
    tmp_path,
    reader,
    identity,
):

    write_events(
        tmp_path,
        event("llm.request", 1),
    )

    with pytest.raises(ReplaySourceNotFoundError):

        reader.get(USER, *identity)


def test_ignores_unrelated_calls(
    tmp_path,
    reader,
):

    write_events(
        tmp_path,
        event("llm.request", 1),
        event(
            "llm.response",
            2,
            call_id=str(uuid4()),
        ),
        event("llm.response", 3),
    )

    source = reader.get(
        USER, RUN, TURN, CALL
    )

    assert source.terminal["sequence"] == 3


def test_rejects_duplicate_requests(
    tmp_path,
    reader,
):

    write_events(
        tmp_path,
        event("llm.request", 1),
        event("llm.request", 2),
    )

    with pytest.raises(InvalidReplaySourceError):

        reader.get(
            USER, RUN, TURN, CALL
        )


def test_rejects_multiple_terminals(
    tmp_path,
    reader,
):

    write_events(
        tmp_path,
        event("llm.request", 1),
        event("llm.response", 2),
        event("llm.error", 3),
    )

    with pytest.raises(InvalidReplaySourceError):

        reader.get(
            USER, RUN, TURN, CALL
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", "gemini"),
        ("model", "qwen3.5:9b"),
        ("purpose", "conversation"),
    ],
)
def test_rejects_inconsistent_terminal(
    tmp_path,
    reader,
    field,
    value,
):

    write_events(
        tmp_path,
        event("llm.request", 1),
        event(
            "llm.response",
            2,
            **{field: value},
        ),
    )

    with pytest.raises(InvalidReplaySourceError):

        reader.get(
            USER, RUN, TURN, CALL
        )


def test_rejects_invalid_event_order(
    tmp_path,
    reader,
):

    write_events(
        tmp_path,
        event("llm.response", 1),
        event("llm.request", 2),
    )

    with pytest.raises(InvalidReplaySourceError):

        reader.get(
            USER, RUN, TURN, CALL
        )