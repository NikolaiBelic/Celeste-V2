import json

from uuid import uuid4

import pytest

from celeste.diagnostics.reader import TraceReader

from celeste.diagnostics.export import TraceExporter

from celeste.diagnostics.tracing import TraceRecorder


@pytest.fixture
def environment(tmp_path):

    user_id = str(uuid4())

    recorder = TraceRecorder(
        tmp_path
    )

    reader = TraceReader(
        tmp_path
    )

    exporter = TraceExporter(
        reader
    )

    return (
        user_id,
        recorder,
        reader,
        exporter,
    )


def test_reader_returns_original_records(environment):

    user_id, recorder, reader, _ = environment

    trace = recorder.start_turn(user_id)

    trace.emit(
        "turn.started",
        {
            "message": "Me llamo Álvaro.",
        },
    )

    with reader.snapshot(user_id) as entries:

        records = list(entries)

    assert len(records) == 1

    assert records[0].error is None

    assert records[0].record["payload"] == {
        "message": "Me llamo Álvaro.",
    }


def test_reader_handles_missing_user_directory(environment):

    _, _, reader, _ = environment

    with reader.snapshot(str(uuid4())) as entries:

        assert list(entries) == []


def test_reader_rejects_invalid_user_id(environment):

    _, _, reader, _ = environment

    with pytest.raises(ValueError):

        with reader.snapshot("../another-user"):

            pass


def test_reader_preserves_order_across_segments(tmp_path):

    user_id = str(uuid4())

    recorder = TraceRecorder(
        tmp_path,
        max_segment_bytes=1,
    )

    trace = recorder.start_turn(user_id)

    for index in range(12):

        trace.emit(
            "test.event",
            {
                "index": index,
            },
        )

    reader = TraceReader(tmp_path)

    with reader.snapshot(user_id) as entries:

        records = list(entries)

    assert [
        entry.record["payload"]["index"]
        for entry in records
    ] == list(range(12))


def test_reader_preserves_order_across_restarts(tmp_path):

    user_id = str(uuid4())

    first = TraceRecorder(tmp_path)

    second = TraceRecorder(tmp_path)

    first.start_turn(user_id).emit(
        "first.run",
        {},
    )

    second.start_turn(user_id).emit(
        "second.run",
        {},
    )

    reader = TraceReader(tmp_path)

    with reader.snapshot(user_id) as entries:

        records = list(entries)

    assert [
        entry.record["event"]
        for entry in records
    ] == [
        "first.run",
        "second.run",
    ]

    assert [
        entry.record["sequence"]
        for entry in records
    ] == [1, 1]


def test_reader_reports_invalid_json(environment):

    user_id, recorder, reader, _ = environment

    recorder.start_turn(user_id).emit(
        "test.event",
        {},
    )

    path = (
        reader.user_directory(user_id)
        / "cognitive.jsonl"
    )

    with path.open("ab") as stream:

        stream.write(b'{"broken":\n')

    with reader.snapshot(user_id) as entries:

        records = list(entries)

    assert len(records) == 2

    assert records[0].record is not None

    assert records[1].error == "invalid_json"


def test_reader_reports_incomplete_line(environment):

    user_id, recorder, reader, _ = environment

    recorder.start_turn(user_id).emit(
        "test.event",
        {},
    )

    path = (
        reader.user_directory(user_id)
        / "cognitive.jsonl"
    )

    with path.open("ab") as stream:

        stream.write(b'{"incomplete":')

    with reader.snapshot(user_id) as entries:

        records = list(entries)

    assert records[-1].error == "incomplete_line"


def test_reader_rejects_foreign_user_record(environment):

    user_id, recorder, reader, _ = environment

    recorder.start_turn(user_id).emit(
        "test.event",
        {},
    )

    path = (
        reader.user_directory(user_id)
        / "cognitive.jsonl"
    )

    record = json.loads(
        path.read_text(
            encoding="utf-8"
        ).splitlines()[0]
    )

    record["user_id"] = str(uuid4())

    record["payload"] = {
        "message": "Foreign private information",
    }

    with path.open(
        "a",
        encoding="utf-8",
    ) as stream:

        stream.write(
            json.dumps(record) + "\n"
        )

    with reader.snapshot(user_id) as entries:

        records = list(entries)

    assert records[-1].record is None

    assert records[-1].error == "user_mismatch"


def test_export_contains_readable_conversation(environment):

    user_id, recorder, _, exporter = environment

    trace = recorder.start_turn(user_id)

    trace.emit(
        "turn.started",
        {
            "message": "¿Cómo se llama mi perra?",
        },
    )

    trace.emit(
        "generation.completed",
        {
            "response": "Tu perra se llama Kenya.",
        },
    )

    result = exporter.export(user_id)

    content = result.path.read_text(
        encoding="utf-8"
    )

    assert result.event_count == 2

    assert result.issue_count == 0

    assert "USER MESSAGE" in content

    assert "¿Cómo se llama mi perra?" in content

    assert "CELESTE RESPONSE" in content

    assert "Tu perra se llama Kenya." in content


def test_export_preserves_unknown_event_payloads(environment):

    user_id, recorder, _, exporter = environment

    trace = recorder.start_turn(user_id)

    trace.emit(
        "future.experimental.event",
        {
            "nested": {
                "scores": [0.1, 0.2, 0.3],
                "decision": "accepted",
            },
        },
    )

    result = exporter.export(user_id)

    content = result.path.read_text(
        encoding="utf-8"
    )

    assert "future.experimental.event" in content

    assert '"scores"' in content

    assert '"decision": "accepted"' in content


def test_repeated_export_does_not_duplicate_events(environment):

    user_id, recorder, _, exporter = environment

    trace = recorder.start_turn(user_id)

    trace.emit("first.event", {})

    first = exporter.export(user_id)

    trace.emit("second.event", {})

    second = exporter.export(user_id)

    content = second.path.read_text(
        encoding="utf-8"
    )

    assert first.path == second.path

    assert first.event_count == 1

    assert second.event_count == 2

    assert content.count(
        '"event": "first.event"'
    ) == 1

    assert content.count(
        '"event": "second.event"'
    ) == 1


def test_export_does_not_include_other_users(environment):

    user_id, recorder, _, exporter = environment

    recorder.start_turn(user_id).emit(
        "turn.started",
        {
            "message": "Kenya",
        },
    )

    recorder.start_turn(str(uuid4())).emit(
        "turn.started",
        {
            "message": "Coco",
        },
    )

    result = exporter.export(user_id)

    content = result.path.read_text(
        encoding="utf-8"
    )

    assert "Kenya" in content

    assert "Coco" not in content


def test_export_reports_integrity_issues(environment):

    user_id, recorder, reader, exporter = environment

    recorder.start_turn(user_id).emit(
        "test.event",
        {},
    )

    path = (
        reader.user_directory(user_id)
        / "cognitive.jsonl"
    )

    with path.open("ab") as stream:

        stream.write(b'{"broken":\n')

    result = exporter.export(user_id)

    content = result.path.read_text(
        encoding="utf-8"
    )

    assert result.event_count == 1

    assert result.issue_count == 1

    assert "TRACE INTEGRITY ISSUE" in content

    assert "invalid_json" in content


def test_export_failure_preserves_previous_file(
    environment,
    monkeypatch,
):

    user_id, recorder, _, exporter = environment

    recorder.start_turn(user_id).emit(
        "test.event",
        {},
    )

    previous = exporter.export(user_id)

    original = previous.path.read_bytes()

    def fail(*args, **kwargs):

        raise OSError("Simulated export failure")

    monkeypatch.setattr(
        exporter,
        "_write_event",
        fail,
    )

    with pytest.raises(OSError):

        exporter.export(user_id)

    assert previous.path.read_bytes() == original

    assert not list(
        previous.path.parent.glob(
            ".cognitive-*.tmp"
        )
    )