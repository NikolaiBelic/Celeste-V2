import json

from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from celeste.diagnostics.context import trace_scope
from celeste.diagnostics.tracing import TraceRecorder

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.evidence_repository import EvidenceRepository
from celeste.memory.semantic.learning_repository import LearningRepository
from celeste.memory.semantic.extractor import SemanticExtractor
from celeste.memory.semantic.learning import LearningService

from celeste.providers.fake import FakeLLMProvider


@pytest.fixture
def environment(tmp_path):

    user_id = str(uuid4())

    database = MemoryDatabase(
        tmp_path / "memory.db",
        user_id,
    )

    database.create()

    episodic = EpisodicRepository(database)
    semantic = SemanticRepository(database)
    learning = LearningRepository(database)
    evidence = EvidenceRepository(database)

    provider = FakeLLMProvider(
        '{"observation": "El usuario tiene una perra llamada Kenya."}'
    )

    extractor = SemanticExtractor(provider)

    indexer = Mock()
    indexer.repository.database = database
    indexer.index = AsyncMock()

    service = LearningService(
        episodic,
        semantic,
        learning,
        extractor,
        indexer,
    )

    recorder = TraceRecorder(
        tmp_path / "traces"
    )

    return {
        "user_id": user_id,
        "episodic": episodic,
        "semantic": semantic,
        "learning": learning,
        "evidence": evidence,
        "provider": provider,
        "extractor": extractor,
        "indexer": indexer,
        "service": service,
        "recorder": recorder,
        "path": (
            tmp_path
            / "traces"
            / user_id
            / "cognitive.jsonl"
        ),
    }


def read_events(environment):

    path = environment["path"]

    if not path.exists():
        return []

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]


def payload(environment, event):

    matches = [
        record["payload"]
        for record in read_events(environment)
        if record["event"] == event
    ]

    assert len(matches) == 1

    return matches[0]


async def learn(environment, message_id):

    trace = environment["recorder"].start_turn(
        environment["user_id"]
    )

    with trace_scope(trace):

        return await environment["service"].learn(
            message_id
        )


@pytest.mark.asyncio
async def test_learning_records_original_context(environment):

    episodic = environment["episodic"]

    previous_id = episodic.add_message(
        "user",
        "Me llamo Nico.",
    )

    assistant_id = episodic.add_message(
        "assistant",
        "Encantada, Nico.",
    )

    source_id = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    await learn(environment, source_id)

    context = payload(
        environment,
        "learning.context",
    )

    assert context["source"]["id"] == source_id

    assert [
        message["id"]
        for message in context["previous_messages"]
    ] == [
        previous_id,
        assistant_id,
    ]


@pytest.mark.asyncio
async def test_learning_records_exact_extraction_prompt(environment):

    message_id = environment["episodic"].add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    await learn(environment, message_id)

    extraction = payload(
        environment,
        "learning.extraction.started",
    )

    assert extraction["response_schema"] == environment["provider"].last_response_schema

    assert extraction["messages"] == (
        environment["provider"].last_messages
    )


@pytest.mark.asyncio
async def test_learning_records_accepted_observation(environment):

    message_id = environment["episodic"].add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    result = await learn(environment, message_id)

    raw = payload(
        environment,
        "learning.extraction.response",
    )

    decision = payload(
        environment,
        "learning.extraction.decision",
    )

    assert raw["raw"] == (
        environment["provider"].response
    )

    assert decision["outcome"] == "ACCEPTED"

    assert decision["observation"] == json.loads(raw["raw"])["observation"]

    assert result["outcome"] == "LEARNED"


@pytest.mark.asyncio
async def test_learning_records_persisted_evidence(environment):

    message_id = environment["episodic"].add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    result = await learn(environment, message_id)

    persisted = payload(
        environment,
        "learning.persistence.completed",
    )

    assert persisted["result"] == result

    assert persisted["evidence_message_ids"] == [
        message_id,
    ]

    evidence = environment["evidence"].get_messages(
        result["semantic_observations_id"]
    )

    assert [
        message["id"]
        for message in evidence
    ] == persisted["evidence_message_ids"]


@pytest.mark.asyncio
async def test_learning_records_indexing(environment):

    message_id = environment["episodic"].add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    result = await learn(environment, message_id)

    completed = payload(
        environment,
        "learning.indexing.completed",
    )

    assert completed["observation_id"] == (
        result["semantic_observations_id"]
    )

    assert completed["duration_ms"] >= 0

    environment["indexer"].index.assert_awaited_once()


@pytest.mark.asyncio
async def test_learning_records_skipped_extraction(environment):

    environment["provider"].response = '{"observation": null}'

    message_id = environment["episodic"].add_message(
        "user",
        "Hola.",
    )

    result = await learn(environment, message_id)

    decision = payload(
        environment,
        "learning.extraction.decision",
    )

    persisted = payload(
        environment,
        "learning.persistence.completed",
    )

    assert decision["outcome"] == "SKIPPED"

    assert decision["reason"] == (
        "null_observation"
    )

    assert result["outcome"] == "SKIPPED"

    assert persisted["evidence_message_ids"] == []

    payload(
        environment,
        "learning.indexing.skipped",
    )

    environment["indexer"].index.assert_not_awaited()


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        ("", "invalid_structured_response"),
        ("   ", "invalid_structured_response"),
        ("NADA\nEl usuario tiene un perro.", "invalid_structured_response"),
        (None, "invalid_response_type"),
    ],
)
@pytest.mark.asyncio
async def test_learning_records_rejected_extraction(
    environment,
    response,
    reason,
):

    environment["provider"].response = response

    message_id = environment["episodic"].add_message(
        "user",
        "Hola.",
    )

    with pytest.raises(ValueError):

        await learn(environment, message_id)

    decision = payload(
        environment,
        "learning.extraction.decision",
    )

    assert decision["outcome"] == "REJECTED"

    assert decision["reason"] == reason

    assert environment["learning"].get_result(
        message_id
    ) is None


@pytest.mark.asyncio
async def test_learning_records_existing_result(environment):

    message_id = environment["episodic"].add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    original = environment["learning"].record_result(
        message_id,
        "Su perra se llama Kenya.",
    )

    result = await learn(environment, message_id)

    checked = payload(
        environment,
        "learning.result.checked",
    )

    assert checked["already_processed"] is True

    assert checked["existing_result"] == original

    assert result == original

    assert not any(
        record["event"] == "learning.extraction.started"
        for record in read_events(environment)
    )


def test_repository_records_reused_result(environment):

    message_id = environment["episodic"].add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    repository = environment["learning"]

    original = repository.record_result(
        message_id,
        "Su perra se llama Kenya.",
    )

    trace = environment["recorder"].start_turn(
        environment["user_id"]
    )

    with trace_scope(trace):

        result = repository.record_result(
            message_id,
            "Su perra se llama Coco.",
        )

    reused = payload(
        environment,
        "learning.persistence.reused",
    )

    assert result == original

    assert reused["result"] == original

    assert reused["discarded_candidate"] == (
        "Su perra se llama Coco."
    )


@pytest.mark.asyncio
async def test_learning_records_indexing_failure(environment):

    environment["indexer"].index.side_effect = (
        RuntimeError("Embedding failure")
    )

    message_id = environment["episodic"].add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    with pytest.raises(RuntimeError):

        await learn(environment, message_id)

    failed = payload(
        environment,
        "learning.indexing.failed",
    )

    assert failed["error_type"] == "RuntimeError"

    assert failed["error"] == "Embedding failure"

    # Persistence succeeded before indexing failed.

    assert environment["learning"].get_result(
        message_id
    )["outcome"] == "LEARNED"


@pytest.mark.asyncio
async def test_learning_does_not_trace_another_user(environment):

    other_user_id = str(uuid4())

    message_id = environment["episodic"].add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    trace = environment["recorder"].start_turn(
        other_user_id
    )

    with trace_scope(trace):

        result = await environment["service"].learn(
            message_id
        )

    assert result["outcome"] == "LEARNED"

    other_path = (
        environment["path"].parent.parent
        / other_user_id
        / "cognitive.jsonl"
    )

    assert not other_path.exists()

    assert not environment["path"].exists()


@pytest.mark.asyncio
async def test_learning_without_tracing(environment):

    message_id = environment["episodic"].add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    result = await environment["service"].learn(
        message_id
    )

    assert result["outcome"] == "LEARNED"

    assert read_events(environment) == []