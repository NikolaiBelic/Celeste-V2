import asyncio
import json

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from celeste.diagnostics.context import trace_scope
from celeste.diagnostics.tracing import TraceRecorder

from celeste.embeddings.ollama import OllamaEmbeddingProvider

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository
from celeste.embeddings.indexer import EmbeddingIndexerBase


@pytest.fixture
def environment(tmp_path):

    user_id = str(uuid4())

    database = MemoryDatabase(
        tmp_path / "memory.db",
        user_id,
    )

    database.create()

    provider = OllamaEmbeddingProvider()

    provider.client = SimpleNamespace(
        embed=AsyncMock(
            return_value=SimpleNamespace(
                model="bge-m3",
                embeddings=[[0.1, 0.2]],
                prompt_eval_count=5,
                total_duration=10_000_000,
                load_duration=2_000_000,
            )
        )
    )

    episodic = EpisodicRepository(database)
    repository = EmbeddingRepository(database)

    indexer = EmbeddingIndexerBase(
        provider,
        repository,
    )

    recorder = TraceRecorder(
        tmp_path / "traces"
    )

    trace = recorder.start_turn(user_id)

    return SimpleNamespace(
        provider=provider,
        repository=repository,
        episodic=episodic,
        indexer=indexer,
        trace=trace,
        recorder=recorder,
        path=(
            tmp_path
            / "traces"
            / user_id
            / "cognitive.jsonl"
        ),
    )


def events(environment):

    if not environment.path.exists():
        return []

    return [
        json.loads(line)
        for line in environment.path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]


def payload(environment, name):

    matches = [
        event["payload"]
        for event in events(environment)
        if event["event"] == name
    ]

    assert len(matches) == 1

    return matches[0]


@pytest.mark.asyncio
async def test_embedding_request_and_response(environment):

    with trace_scope(environment.trace):

        vectors = await environment.provider.embed(
            ["Kenya"]
        )

    request = payload(
        environment,
        "embeddings.request",
    )

    response = payload(
        environment,
        "embeddings.response",
    )

    assert request["texts"] == ["Kenya"]

    assert response["vectors"] == vectors

    assert response["dimensions"] == [2]

    assert response["call_id"] == request["call_id"]

    assert response["metrics"]["prompt_tokens"] == 5

    assert response["metrics"]["total_duration_ms"] == 10

    assert response["metrics"]["load_duration_ms"] == 2


@pytest.mark.asyncio
async def test_empty_input_does_not_call_provider(environment):

    with trace_scope(environment.trace):

        assert await environment.provider.embed([]) == []

    environment.provider.client.embed.assert_not_awaited()

    assert events(environment) == []


@pytest.mark.asyncio
async def test_embedding_provider_failure(environment):

    environment.provider.client.embed.side_effect = (
        RuntimeError("Provider failed")
    )

    with trace_scope(environment.trace):

        with pytest.raises(RuntimeError):

            await environment.provider.embed(["Kenya"])

    failure = payload(
        environment,
        "embeddings.error",
    )

    assert failure["error_type"] == "RuntimeError"


@pytest.mark.asyncio
async def test_embedding_provider_cancellation(environment):

    environment.provider.client.embed.side_effect = (
        asyncio.CancelledError()
    )

    with trace_scope(environment.trace):

        with pytest.raises(asyncio.CancelledError):

            await environment.provider.embed(["Kenya"])

    payload(
        environment,
        "embeddings.cancelled",
    )


@pytest.mark.asyncio
async def test_indexing_records_persisted_float32_vector(
    environment,
):

    message_id = environment.episodic.add_message(
        "user",
        "Kenya",
    )

    with trace_scope(environment.trace):

        await environment.indexer._index(
            message_id,
            "Kenya",
        )

    persisted = payload(
        environment,
        "embeddings.persistence.completed",
    )

    stored_vector = environment.repository.get(
        message_id,
        "bge-m3",
    )

    assert persisted["source"] == "episodic"

    assert persisted["entity_id"] == message_id

    assert persisted["storage_type"] == "float32"

    assert persisted["storage_bytes"] == 8

    assert persisted["vector"] == stored_vector

    payload(
        environment,
        "embeddings.index.completed",
    )


@pytest.mark.asyncio
async def test_existing_embedding_is_reused(environment):

    message_id = environment.episodic.add_message(
        "user",
        "Kenya",
    )

    environment.repository.save(
        message_id,
        "bge-m3",
        [0.1, 0.2],
    )

    with trace_scope(environment.trace):

        await environment.indexer._index(
            message_id,
            "Kenya",
        )

    reused = payload(
        environment,
        "embeddings.index.reused",
    )

    assert reused["item_id"] == message_id

    assert reused["dimensions"] == 2

    environment.provider.client.embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_indexing_records_validation_failure(environment):

    environment.provider.client.embed.return_value = (
        SimpleNamespace(embeddings=[])
    )

    message_id = environment.episodic.add_message(
        "user",
        "Kenya",
    )

    with trace_scope(environment.trace):

        with pytest.raises(RuntimeError):

            await environment.indexer._index(
                message_id,
                "Kenya",
            )

    failure = payload(
        environment,
        "embeddings.index.failed",
    )

    assert failure["phase"] == "validation"

    assert environment.repository.get(
        message_id,
        "bge-m3",
    ) is None


def test_failed_persistence_does_not_record_success(environment):

    with trace_scope(environment.trace):

        with pytest.raises(ValueError):

            environment.repository.save(
                999,
                "bge-m3",
                [0.1, 0.2],
            )

    assert events(environment) == []


@pytest.mark.asyncio
async def test_indexing_does_not_trace_another_user(environment):

    message_id = environment.episodic.add_message(
        "user",
        "Kenya",
    )

    other_user_id = str(uuid4())

    trace = environment.recorder.start_turn(
        other_user_id
    )

    with trace_scope(trace):

        await environment.indexer._index(
            message_id,
            "Kenya",
        )

    assert events(environment) == []

    assert not (
        environment.path.parent.parent
        / other_user_id
        / "cognitive.jsonl"
    ).exists()

    assert environment.repository.get(
        message_id,
        "bge-m3",
    ) is not None


@pytest.mark.asyncio
async def test_embedding_without_tracing(environment):

    assert await environment.provider.embed(
        ["Kenya"]
    ) == [[0.1, 0.2]]

    assert events(environment) == []