import json

import asyncio

from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.evidence_repository import EvidenceRepository
from celeste.memory.semantic.embedding_repository import SemanticEmbeddingRepository
from celeste.memory.semantic.learning_repository import LearningRepository
from celeste.memory.semantic.extractor import SemanticExtractor
from celeste.memory.semantic.indexer import SemanticIndexer
from celeste.memory.semantic.learning import LearningService


OBSERVATION = "La perra del usuario se llama Kenya."


@pytest.fixture
def database(tmp_path):

    database = MemoryDatabase(
        tmp_path / "memory.db",
        str(uuid4()),
    )

    database.create()

    return database


@pytest.fixture
def provider():

    return Mock(
        chat=AsyncMock(
            return_value=json.dumps({"observation": OBSERVATION})
        )
    )


@pytest.fixture
def embeddings():

    return Mock(
        model="bge-m3",
        embed=AsyncMock(
            return_value=[[0.1, 0.2, 0.3]]
        ),
    )


@pytest.fixture
def service(database, provider, embeddings):

    return LearningService(
        episodic=EpisodicRepository(database),
        semantic=SemanticRepository(database),
        learning=LearningRepository(database),
        extractor=SemanticExtractor(provider),
        indexer=SemanticIndexer(
            embeddings,
            SemanticEmbeddingRepository(database),
        ),
    )


@pytest.fixture
def source_message(service):

    return service.episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )


@pytest.mark.asyncio
async def test_complete_learning(
    service,
    source_message,
    provider,
    embeddings,
):

    result = await service.learn(
        source_message
    )

    observation_id = result[
        "semantic_observations_id"
    ]

    assert result["outcome"] == "LEARNED"

    assert service.semantic.get_observation(
        observation_id
    )["content"] == OBSERVATION

    evidence = EvidenceRepository(
        service.database
    )

    assert evidence.get_messages(
        observation_id
    )[0]["id"] == source_message

    assert service.indexer.repository.get(
        observation_id,
        "bge-m3",
    ) == pytest.approx(
        [0.1, 0.2, 0.3]
    )

    provider.chat.assert_awaited_once()

    embeddings.embed.assert_awaited_once_with(
        [OBSERVATION]
    )


@pytest.mark.asyncio
async def test_skipped_learning(
    service,
    provider,
    embeddings,
):

    provider.chat.return_value = '{"observation": null}'

    message_id = service.episodic.add_message(
        "user",
        "Gracias.",
    )

    result = await service.learn(message_id)

    assert result["outcome"] == "SKIPPED"

    assert service.semantic.count() == 0

    embeddings.embed.assert_not_called()


@pytest.mark.asyncio
async def test_repeated_learning_is_idempotent(
    service,
    source_message,
    provider,
    embeddings,
):

    first = await service.learn(
        source_message
    )

    second = await service.learn(
        source_message
    )

    assert first == second

    assert service.semantic.count() == 1

    provider.chat.assert_awaited_once()

    embeddings.embed.assert_awaited_once()


@pytest.mark.asyncio
async def test_repeated_skipped_learning(
    service,
    source_message,
    provider,
    embeddings,
):

    provider.chat.return_value = '{"observation": null}'

    first = await service.learn(
        source_message
    )

    second = await service.learn(
        source_message
    )

    assert first == second

    provider.chat.assert_awaited_once()

    embeddings.embed.assert_not_called()


@pytest.mark.asyncio
async def test_embedding_failure_preserves_learning(
    service,
    source_message,
    embeddings,
    provider,
):

    embeddings.embed.side_effect = [
        RuntimeError("Embedding provider unavailable"),
        [[0.1, 0.2, 0.3]],
    ]

    with pytest.raises(
        RuntimeError,
        match="Embedding provider unavailable",
    ):

        await service.learn(source_message)

    stored = service.learning.get_result(
        source_message
    )

    assert stored["outcome"] == "LEARNED"

    assert service.semantic.count() == 1

    result = await service.learn(
        source_message
    )

    assert result == stored

    assert service.semantic.count() == 1

    provider.chat.assert_awaited_once()

    assert embeddings.embed.await_count == 2

    assert service.indexer.repository.get(
        result["semantic_observations_id"],
        "bge-m3",
    ) == pytest.approx(
        [0.1, 0.2, 0.3]
    )


@pytest.mark.asyncio
async def test_extraction_failure_does_not_mark_processed(
    service,
    source_message,
    provider,
    embeddings,
):

    provider.chat.side_effect = RuntimeError(
        "LLM unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="LLM unavailable",
    ):

        await service.learn(source_message)

    assert service.learning.get_result(
        source_message
    ) is None

    assert service.semantic.count() == 0

    embeddings.embed.assert_not_called()


@pytest.mark.asyncio
async def test_learning_context_excludes_future_messages(
    service,
    provider,
):

    service.context_limit = 2

    service.episodic.add_message(
        "user",
        "OLD_DISTRACTOR",
    )

    service.episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    service.episodic.add_message(
        "assistant",
        "Cuanto pesa?",
    )

    target = service.episodic.add_message(
        "user",
        "Pesa 16 kilos.",
    )

    service.episodic.add_message(
        "user",
        "FUTURE_MESSAGE",
    )

    await service.learn(target)

    prompt = provider.chat.call_args.args[0][0][
        "content"
    ]

    assert "OLD_DISTRACTOR" not in prompt

    assert "FUTURE_MESSAGE" not in prompt

    assert "Mi perra se llama Kenya." in prompt

    assert "Cuanto pesa?" in prompt

    assert "Pesa 16 kilos." in prompt


@pytest.mark.asyncio
async def test_unknown_message_is_rejected(
    service,
    provider,
):

    with pytest.raises(
        ValueError,
        match="Source message not found",
    ):

        await service.learn(999)

    provider.chat.assert_not_called()


@pytest.mark.asyncio
async def test_cannot_learn_assistant_message(
    service,
    provider,
):

    message_id = service.episodic.add_message(
        "assistant",
        "Kenya pesa 16 kilos.",
    )

    with pytest.raises(
        ValueError,
        match="requires a user message",
    ):

        await service.learn(message_id)

    provider.chat.assert_not_called()


@pytest.mark.parametrize(
    "same_owner",
    [True, False],
)
def test_rejects_mixed_memory_components(
    service,
    tmp_path,
    same_owner,
):

    other_database = MemoryDatabase(
        tmp_path / "other.db",
        (
            service.database.user_id
            if same_owner
            else str(uuid4())
        ),
    )

    other_database.create()

    with pytest.raises(
        ValueError,
        match="Learning components must use",
    ):

        LearningService(
            episodic=service.episodic,
            semantic=SemanticRepository(
                other_database
            ),
            learning=service.learning,
            extractor=service.extractor,
            indexer=service.indexer,
        )


@pytest.mark.asyncio
async def test_concurrent_learning_uses_single_inference(
    service,
    source_message,
    provider,
    embeddings,
):

    results = await asyncio.gather(
        service.learn(source_message),
        service.learn(source_message),
    )

    assert results[0] == results[1]

    assert service.semantic.count() == 1

    provider.chat.assert_awaited_once()

    embeddings.embed.assert_awaited_once()


@pytest.mark.asyncio
async def test_unexpected_embedding_count(
    service,
    source_message,
    embeddings,
):

    embeddings.embed.return_value = []

    with pytest.raises(
        RuntimeError,
        match="Unexpected number of embeddings",
    ):

        await service.learn(source_message)

    assert service.learning.get_result(
        source_message
    )["outcome"] == "LEARNED"

    assert service.semantic.count() == 1


@pytest.mark.asyncio
async def test_invalid_structured_response_does_not_persist(
    service,
    source_message,
    provider,
    embeddings,
):

    provider.chat.return_value = "No hay información nueva que conservar."

    with pytest.raises(ValueError, match="Invalid structured semantic extraction response"):

        await service.learn(source_message)

    assert service.learning.get_result(source_message) is None
    assert service.semantic.count() == 0
    embeddings.embed.assert_not_called()
