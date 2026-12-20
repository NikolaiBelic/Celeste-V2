from uuid import uuid4

import pytest

from celeste.diagnostics.tracing import TraceRecorder
from celeste.diagnostics.reader import TraceReader
from celeste.diagnostics.inspection import CognitiveInspector


@pytest.fixture
def environment(tmp_path):

    user_id = str(uuid4())

    recorder = TraceRecorder(tmp_path)

    reader = TraceReader(tmp_path)

    inspector = CognitiveInspector(
        reader,
        user_id,
    )

    return user_id, recorder, inspector


def test_empty_inspector(environment):

    user_id, _, inspector = environment

    page = inspector.list_turns()

    assert page.user_id == user_id

    assert page.total == 0

    assert page.turns == ()

    assert page.next_before_turn_id is None


def test_inspector_returns_completed_turn(environment):

    user_id, recorder, inspector = environment

    trace = recorder.start_turn(user_id)

    trace.emit(
        "turn.started",
        {"message": "Me llamo Nico."},
    )

    trace.emit(
        "episodic.persisted",
        {
            "user_message_id": 1,
            "assistant_message_id": 2,
        },
    )

    trace.emit(
        "turn.completed",
        {"duration_ms": 1500},
    )

    page = inspector.list_turns()

    assert page.total == 1

    turn = page.turns[0]

    assert turn.turn_id == trace.turn_id

    assert turn.status == "completed"

    assert turn.message_preview == "Me llamo Nico."

    assert turn.event_count == 3

    assert turn.user_message_id == 1

    assert turn.assistant_message_id == 2

    assert turn.duration_ms == 1500


def test_inspector_returns_failed_turn(environment):

    user_id, recorder, inspector = environment

    trace = recorder.start_turn(user_id)

    trace.emit(
        "turn.started",
        {"message": "Hola"},
    )

    trace.emit(
        "turn.failed",
        {"error_type": "RuntimeError"},
    )

    turn = inspector.list_turns().turns[0]

    assert turn.status == "failed"

    assert turn.error_type == "RuntimeError"

    assert turn.user_message_id is None


def test_inspector_tracks_interleaved_learning(environment):

    user_id, recorder, inspector = environment

    first = recorder.start_turn(user_id)

    second = recorder.start_turn(user_id)

    first.emit(
        "turn.started",
        {"message": "Tengo una perra."},
    )

    first.emit("learning.scheduled", {})

    first.emit("turn.completed", {})

    second.emit(
        "turn.started",
        {"message": "Hola de nuevo."},
    )

    first.emit(
        "learning.completed",
        {"outcome": "LEARNED"},
    )

    page = inspector.list_turns()

    assert page.turns[0].turn_id == second.turn_id

    assert page.turns[1].turn_id == first.turn_id

    assert page.turns[0].learning_status == "unknown"

    assert page.turns[1].learning_status == "learned"

    assert page.turns[1].status == "completed"


def test_turn_pagination(environment):

    user_id, recorder, inspector = environment

    turns = []

    for index in range(5):

        trace = recorder.start_turn(user_id)

        trace.emit(
            "turn.started",
            {"message": f"Message {index}"},
        )

        turns.append(trace.turn_id)

    first = inspector.list_turns(limit=2)

    second = inspector.list_turns(
        limit=2,
        before_turn_id=first.next_before_turn_id,
    )

    third = inspector.list_turns(
        limit=2,
        before_turn_id=second.next_before_turn_id,
    )

    assert [
        turn.turn_id
        for turn in (
            *first.turns,
            *second.turns,
            *third.turns,
        )
    ] == list(reversed(turns))

    assert first.total == 5

    assert third.next_before_turn_id is None


def test_event_pagination(environment):

    user_id, recorder, inspector = environment

    trace = recorder.start_turn(user_id)

    for index in range(5):

        trace.emit(
            "test.event",
            {"value": index},
        )

    first = inspector.get_turn(
        trace.turn_id,
        limit=2,
    )

    second = inspector.get_turn(
        trace.turn_id,
        limit=2,
        after_index=first.next_after_index,
    )

    third = inspector.get_turn(
        trace.turn_id,
        limit=2,
        after_index=second.next_after_index,
    )

    events = (
        *first.events,
        *second.events,
        *third.events,
    )

    assert [
        event.index
        for event in events
    ] == [1, 2, 3, 4, 5]

    assert [
        event.record["payload"]["value"]
        for event in events
    ] == list(range(5))

    assert third.next_after_index is None


def test_inspector_preserves_unknown_events(environment):

    user_id, recorder, inspector = environment

    trace = recorder.start_turn(user_id)

    trace.emit(
        "future.experimental.event",
        {
            "vector": [0.1, 0.2],
            "decision": "accepted",
        },
    )

    page = inspector.get_turn(
        trace.turn_id
    )

    assert page.events[0].record["payload"] == {
        "vector": [0.1, 0.2],
        "decision": "accepted",
    }


def test_inspector_isolates_users(environment):

    user_id, recorder, inspector = environment

    own = recorder.start_turn(user_id)

    foreign = recorder.start_turn(str(uuid4()))

    own.emit(
        "turn.started",
        {"message": "Kenya"},
    )

    foreign.emit(
        "turn.started",
        {"message": "Coco"},
    )

    page = inspector.list_turns()

    assert page.total == 1

    assert page.turns[0].message_preview == "Kenya"

    with pytest.raises(LookupError):

        inspector.get_turn(
            foreign.turn_id
        )


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101, True, "20"],
)
def test_inspector_rejects_invalid_page_limit(
    environment,
    limit,
):

    _, _, inspector = environment

    with pytest.raises(ValueError):

        inspector.list_turns(limit=limit)


def test_inspector_rejects_missing_turn(environment):

    _, _, inspector = environment

    with pytest.raises(LookupError):

        inspector.get_turn(str(uuid4()))


def test_snapshot_does_not_include_later_events(tmp_path):

    user_id = str(uuid4())

    recorder = TraceRecorder(tmp_path)

    reader = TraceReader(tmp_path)

    trace = recorder.start_turn(user_id)

    trace.emit(
        "first.event",
        {},
    )

    with reader.snapshot(user_id) as entries:

        assert trace.emit(
            "second.event",
            {},
        )

        records = list(entries)

    assert [
        entry.record["event"]
        for entry in records
    ] == ["first.event"]

    with reader.snapshot(user_id) as entries:

        assert len(list(entries)) == 2