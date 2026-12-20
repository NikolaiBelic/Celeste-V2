import asyncio
import json

from uuid import uuid4
from unittest.mock import AsyncMock, Mock

import pytest

from celeste.core.assistant import Celeste

from celeste.diagnostics.context import (
    get_current_trace,
    emit_trace,
    trace_scope,
)

from celeste.diagnostics.tracing import TraceRecorder

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository

from celeste.providers.fake import FakeLLMProvider


@pytest.fixture
def repository(tmp_path):

    database = MemoryDatabase(
        tmp_path / "memory.db",
        str(uuid4()),
    )

    database.create()

    return EpisodicRepository(database)


@pytest.fixture
def recorder(tmp_path):

    return TraceRecorder(
        tmp_path / "traces"
    )


def read_events(recorder, user_id):

    path = (
        recorder.directory
        / user_id
        / "cognitive.jsonl"
    )

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]


def find_event(events, name):

    return next(
        event
        for event in events
        if event["event"] == name
    )


def test_trace_context_is_restored(recorder):

    trace = recorder.start_turn(str(uuid4()))

    assert get_current_trace() is None

    with trace_scope(trace):

        assert get_current_trace() is trace

        with trace_scope(None):

            assert get_current_trace() is None

        assert get_current_trace() is trace

    assert get_current_trace() is None


def test_trace_event_without_context():

    assert emit_trace(
        "test.event",
        {},
    ) is False


@pytest.mark.asyncio
async def test_turn_records_complete_conversation(
    repository,
    recorder,
):

    provider = FakeLLMProvider(
        response="Hola, Nico."
    )

    assistant = Celeste(
        provider,
        repository,
        trace_recorder=recorder,
    )

    response = await assistant.respond("Hola")

    events = read_events(
        recorder,
        assistant.user_id,
    )

    assert response == "Hola, Nico."

    assert [
        event["event"]
        for event in events
    ] == [
        "turn.started",
        "context.recent",
        "generation.started",
        "generation.completed",
        "episodic.persisted",
        "learning.disabled",
        "turn.completed",
    ]

    assert len({
        event["turn_id"]
        for event in events
    }) == 1

    generation = find_event(
        events,
        "generation.started",
    )

    assert generation["payload"]["messages"] == (
        provider.last_messages
    )

    completed = find_event(
        events,
        "generation.completed",
    )

    assert completed["payload"]["response"] == response

    persisted = find_event(
        events,
        "episodic.persisted",
    )

    messages = repository.get_messages()

    assert (
        persisted["payload"]["user_message_id"]
        == messages[0]["id"]
    )

    assert (
        persisted["payload"]["assistant_message_id"]
        == messages[1]["id"]
    )

    assert get_current_trace() is None


@pytest.mark.asyncio
async def test_learning_keeps_original_turn(
    repository,
    recorder,
):

    learning = Mock(database=repository.database)

    started = asyncio.Event()
    release = asyncio.Event()

    async def learn(message_id):

        started.set()

        await release.wait()

        emit_trace(
            "test.learning.internal",
            {"message_id": message_id},
        )

        return {
            "outcome": "LEARNED",
            "semantic_observations_id": 42,
        }

    learning.learn = AsyncMock(side_effect=learn)

    assistant = Celeste(
        FakeLLMProvider(),
        repository,
        learning=learning,
        trace_recorder=recorder,
    )

    await assistant.respond("Primer mensaje")

    await asyncio.wait_for(
        started.wait(),
        timeout=5,
    )

    first_events = read_events(
        recorder,
        assistant.user_id,
    )

    first_turn = first_events[0]["turn_id"]

    second_task = asyncio.create_task(
        assistant.respond("Segundo mensaje")
    )

    await asyncio.sleep(0)

    release.set()

    await asyncio.wait_for(
        second_task,
        timeout=5,
    )

    await assistant.flush_learning()

    events = read_events(
        recorder,
        assistant.user_id,
    )

    turns = [
        event["turn_id"]
        for event in events
        if event["event"] == "turn.started"
    ]

    assert len(turns) == 2

    assert turns[0] == first_turn
    assert turns[0] != turns[1]

    for turn_id in turns:

        turn_events = [
            event
            for event in events
            if event["turn_id"] == turn_id
        ]

        persisted = find_event(
            turn_events,
            "episodic.persisted",
        )

        internal = find_event(
            turn_events,
            "test.learning.internal",
        )

        completed = find_event(
            turn_events,
            "learning.completed",
        )

        assert (
            internal["payload"]["message_id"]
            == persisted["payload"]["user_message_id"]
            == completed["payload"]["message_id"]
        )

        assert (
            completed["payload"]["observation_id"]
            == 42
        )


@pytest.mark.asyncio
async def test_skipped_learning_is_recorded(
    repository,
    recorder,
):

    learning = Mock(database=repository.database)

    learning.learn = AsyncMock(
        return_value={
            "outcome": "SKIPPED",
            "semantic_observations_id": None,
        }
    )

    assistant = Celeste(
        FakeLLMProvider(),
        repository,
        learning=learning,
        trace_recorder=recorder,
    )

    await assistant.respond("Gracias")

    await assistant.flush_learning()

    event = find_event(
        read_events(recorder, assistant.user_id),
        "learning.completed",
    )

    assert event["payload"]["outcome"] == "SKIPPED"
    assert event["payload"]["observation_id"] is None


@pytest.mark.asyncio
async def test_failed_generation_is_recorded(
    repository,
    recorder,
):

    provider = Mock()

    provider.chat = AsyncMock(
        side_effect=RuntimeError("Unavailable")
    )

    assistant = Celeste(
        provider,
        repository,
        trace_recorder=recorder,
    )

    with pytest.raises(RuntimeError):

        await assistant.respond("Hola")

    events = read_events(
        recorder,
        assistant.user_id,
    )

    assert events[-1]["event"] == "turn.failed"

    assert (
        events[-1]["payload"]["error_type"]
        == "RuntimeError"
    )

    assert repository.get_messages() == []
    assert get_current_trace() is None


@pytest.mark.asyncio
async def test_failed_learning_is_recorded(
    repository,
    recorder,
):

    learning = Mock(database=repository.database)

    learning.learn = AsyncMock(
        side_effect=RuntimeError("Unavailable")
    )

    assistant = Celeste(
        FakeLLMProvider(),
        repository,
        learning=learning,
        trace_recorder=recorder,
    )

    await assistant.respond("Hola")

    await assistant.flush_learning()

    event = find_event(
        read_events(recorder, assistant.user_id),
        "learning.failed",
    )

    assert event["payload"]["error_type"] == (
        "RuntimeError"
    )

    assert len(repository.get_messages()) == 2


@pytest.mark.asyncio
async def test_trace_failure_does_not_break_conversation(
    repository,
    recorder,
    monkeypatch,
):

    def fail(*args, **kwargs):

        raise OSError("Disk unavailable")

    monkeypatch.setattr(
        recorder,
        "_append",
        fail,
    )

    assistant = Celeste(
        FakeLLMProvider("Respuesta"),
        repository,
        trace_recorder=recorder,
    )

    assert await assistant.respond("Hola") == "Respuesta"

    assert len(repository.get_messages()) == 2

    assert recorder.failed_events > 0