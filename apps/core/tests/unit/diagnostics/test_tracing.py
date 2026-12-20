import json

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from uuid import uuid4

import pytest

from celeste.diagnostics.tracing import (
    TRACE_SCHEMA_VERSION,
    TraceRecorder,
)


@pytest.fixture
def recorder(tmp_path):

    return TraceRecorder(
        tmp_path / "cognitive"
    )


@pytest.fixture
def user_id():

    return str(uuid4())


def read_records(recorder, user_id):

    directory = (
        recorder.directory / user_id
    )

    archives = sorted(
        directory.glob("cognitive.*.jsonl"),
        key=lambda path: int(
            path.name.split(".")[1]
        ),
    )

    active = directory / "cognitive.jsonl"

    paths = archives + (
        [active] if active.exists() else []
    )

    records = []

    for path in paths:

        records.extend(
            json.loads(line)

            for line in path.read_text(
                encoding="utf-8"
            ).splitlines()
        )

    return records


def test_persists_structured_event(
    recorder,
    user_id,
):

    turn = recorder.start_turn(user_id)

    assert turn.emit(
        "turn.started",
        {
            "message": "Hola Celeste.",
        },
    )

    records = read_records(
        recorder,
        user_id,
    )

    assert len(records) == 1

    event = records[0]

    assert event["schema_version"] == (
        TRACE_SCHEMA_VERSION
    )

    assert event["run_id"] == recorder.run_id
    assert event["turn_id"] == turn.turn_id
    assert event["user_id"] == user_id
    assert event["sequence"] == 1
    assert event["event"] == "turn.started"

    assert event["payload"] == {
        "message": "Hola Celeste.",
    }

    timestamp = datetime.fromisoformat(
        event["timestamp"]
    )

    assert timestamp.tzinfo is not None


def test_preserves_original_content(
    recorder,
    user_id,
):

    content = (
        "Me llamo Álvaro.\n"
        "Mi perra se llama Kenya. 🐾\n\n"
        "**Texto original**"
    )

    turn = recorder.start_turn(user_id)

    assert turn.emit(
        "generation.completed",
        {"response": content},
    )

    record = read_records(
        recorder,
        user_id,
    )[0]

    assert record["payload"]["response"] == (
        content
    )


def test_correlates_asynchronous_events(
    recorder,
    user_id,
):

    first = recorder.start_turn(user_id)

    second = recorder.start_turn(user_id)

    first.emit(
        "turn.started",
        {},
    )

    second.emit(
        "turn.started",
        {},
    )

    first.emit(
        "learning.completed",
        {"outcome": "LEARNED"},
    )

    records = read_records(
        recorder,
        user_id,
    )

    assert [
        record["turn_id"]
        for record in records
    ] == [
        first.turn_id,
        second.turn_id,
        first.turn_id,
    ]


def test_preserves_event_order(
    recorder,
    user_id,
):

    turn = recorder.start_turn(user_id)

    for index in range(5):

        assert turn.emit(
            "test.event",
            {"index": index},
        )

    records = read_records(
        recorder,
        user_id,
    )

    assert [
        record["sequence"]
        for record in records
    ] == [1, 2, 3, 4, 5]


def test_isolates_users(
    recorder,
    user_id,
):

    another_user = str(uuid4())

    first = recorder.start_turn(user_id)

    second = recorder.start_turn(
        another_user
    )

    assert first.emit(
        "turn.started",
        {"message": "Kenya"},
    )

    assert second.emit(
        "turn.started",
        {"message": "Coco"},
    )

    assert read_records(
        recorder,
        user_id,
    )[0]["payload"]["message"] == "Kenya"

    assert read_records(
        recorder,
        another_user,
    )[0]["payload"]["message"] == "Coco"


def test_restarts_append_to_same_file(
    tmp_path,
    user_id,
):

    first = TraceRecorder(tmp_path)

    assert first.start_turn(user_id).emit(
        "first.run",
        {"message": "Hola"},
    )

    second = TraceRecorder(tmp_path)

    assert second.start_turn(user_id).emit(
        "second.run",
        {"message": "Otra vez"},
    )

    assert first.run_id != second.run_id

    directory = tmp_path / user_id

    files = list(
        directory.glob("*.jsonl")
    )

    assert len(files) == 1

    assert files[0].name == "cognitive.jsonl"

    records = read_records(
        second,
        user_id,
    )

    assert len(records) == 2

    assert records[0]["run_id"] == first.run_id
    assert records[1]["run_id"] == second.run_id


def test_rotation_preserves_all_events(
    tmp_path,
    user_id,
):

    recorder = TraceRecorder(
        tmp_path,
        max_segment_bytes=100,
    )

    turn = recorder.start_turn(user_id)

    for index in range(3):

        assert turn.emit(
            "test.event",
            {
                "index": index,
                "content": "x" * 100,
            },
        )

    directory = tmp_path / user_id

    assert (
        directory / "cognitive.000001.jsonl"
    ).exists()

    assert (
        directory / "cognitive.000002.jsonl"
    ).exists()

    assert (
        directory / "cognitive.jsonl"
    ).exists()

    records = read_records(
        recorder,
        user_id,
    )

    assert [
        record["payload"]["index"]
        for record in records
    ] == [0, 1, 2]


def test_rotation_continues_after_restart(
    tmp_path,
    user_id,
):

    for index in range(3):

        recorder = TraceRecorder(
            tmp_path,
            max_segment_bytes=100,
        )

        assert recorder.start_turn(user_id).emit(
            "test.event",
            {"index": index},
        )

    directory = tmp_path / user_id

    assert (
        directory / "cognitive.000001.jsonl"
    ).exists()

    assert (
        directory / "cognitive.000002.jsonl"
    ).exists()

    records = read_records(
        recorder,
        user_id,
    )

    assert [
        record["payload"]["index"]
        for record in records
    ] == [0, 1, 2]


def test_preserves_incomplete_file_on_recovery(
    recorder,
    user_id,
):

    directory = (
        recorder.directory / user_id
    )

    directory.mkdir(
        parents=True
    )

    active = directory / "cognitive.jsonl"

    original = b'{"incomplete":'

    active.write_bytes(original)

    turn = recorder.start_turn(user_id)

    assert turn.emit(
        "test.recovered",
        {},
    )

    archive = (
        directory / "cognitive.000001.jsonl"
    )

    assert archive.read_bytes() == original

    record = json.loads(
        active.read_text(
            encoding="utf-8"
        )
    )

    assert record["event"] == "test.recovered"


def test_preserves_payload_snapshot(
    recorder,
    user_id,
):

    turn = recorder.start_turn(user_id)

    payload = {
        "candidates": [1, 2],
    }

    assert turn.emit(
        "retrieval.completed",
        payload,
    )

    payload["candidates"].append(3)

    records = read_records(
        recorder,
        user_id,
    )

    assert records[0]["payload"] == {
        "candidates": [1, 2],
    }


def test_serialization_failure_does_not_stop_recorder(
    recorder,
    user_id,
):

    turn = recorder.start_turn(user_id)

    assert not turn.emit(
        "test.invalid",
        {"value": object()},
    )

    assert turn.emit(
        "test.valid",
        {"value": 123},
    )

    assert recorder.failed_events == 1

    records = read_records(
        recorder,
        user_id,
    )

    assert len(records) == 1

    assert records[0]["sequence"] == 2


def test_rejects_non_finite_scores(
    recorder,
    user_id,
):

    turn = recorder.start_turn(user_id)

    assert not turn.emit(
        "test.invalid",
        {"score": float("nan")},
    )

    assert recorder.failed_events == 1


def test_persistence_failure_is_reported(
    tmp_path,
    user_id,
):

    invalid_directory = (
        tmp_path / "not-a-directory"
    )

    invalid_directory.write_text(
        "test",
        encoding="utf-8",
    )

    recorder = TraceRecorder(
        invalid_directory
    )

    turn = recorder.start_turn(user_id)

    assert not turn.emit(
        "test.event",
        {},
    )

    assert recorder.failed_events == 1


def test_concurrent_events_preserve_sequence(
    recorder,
    user_id,
):

    turn = recorder.start_turn(user_id)

    def write_event(index):

        return turn.emit(
            "test.concurrent",
            {"index": index},
        )

    with ThreadPoolExecutor(
        max_workers=4
    ) as executor:

        results = list(
            executor.map(
                write_event,
                range(20),
            )
        )

    assert all(results)

    records = read_records(
        recorder,
        user_id,
    )

    assert [
        record["sequence"]
        for record in records
    ] == list(range(1, 21))


def test_multiple_recorders_share_file_safely(
    tmp_path,
    user_id,
):

    first = TraceRecorder(tmp_path)
    second = TraceRecorder(tmp_path)

    turns = [
        first.start_turn(user_id),
        second.start_turn(user_id),
    ]

    def write_event(index):

        return turns[index % 2].emit(
            "test.concurrent",
            {"index": index},
        )

    with ThreadPoolExecutor(
        max_workers=4
    ) as executor:

        results = list(
            executor.map(
                write_event,
                range(20),
            )
        )

    assert all(results)

    records = read_records(
        first,
        user_id,
    )

    assert len(records) == 20

    assert sorted(
        record["payload"]["index"]
        for record in records
    ) == list(range(20))


@pytest.mark.parametrize(
    "user_id",
    [
        "",
        "not-a-uuid",
        "../other-user",
        "../../",
        None,
    ],
)
def test_rejects_invalid_user_id(
    recorder,
    user_id,
):

    with pytest.raises(ValueError):

        recorder.start_turn(user_id)


@pytest.mark.parametrize(
    "size",
    [
        0,
        -1,
        True,
        1.5,
    ],
)
def test_rejects_invalid_segment_size(
    tmp_path,
    size,
):

    with pytest.raises(ValueError):

        TraceRecorder(
            tmp_path,
            max_segment_bytes=size,
        )