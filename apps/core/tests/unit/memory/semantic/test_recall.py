from uuid import uuid4
from unittest.mock import AsyncMock, Mock

import pytest

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.evidence_repository import EvidenceRepository
from celeste.memory.semantic.embedding_repository import SemanticEmbeddingRepository
from celeste.memory.semantic.vector_search import SemanticVectorSearch
from celeste.memory.semantic.text_search import SemanticTextSearch
from celeste.memory.semantic.hybrid_search import SemanticHybridSearch
from celeste.memory.semantic.recall import SemanticRecall


@pytest.fixture
def database(tmp_path):

    database = MemoryDatabase(
        tmp_path / "memory.db",
        str(uuid4()),
    )

    database.create()

    return database


@pytest.fixture
def embeddings():

    provider = Mock()
    provider.model = "bge-m3"

    provider.embed = AsyncMock(
        return_value=[[1.0, 0.0]]
    )

    return provider


@pytest.fixture
def recall(database, embeddings):

    search = SemanticHybridSearch(
        SemanticVectorSearch(database),
        SemanticTextSearch(database),
    )

    return SemanticRecall(
        embeddings,
        search,
        EvidenceRepository(database),
    )


@pytest.mark.asyncio
async def test_recovers_observation_with_evidence(
    database,
    recall,
):

    episodic = EpisodicRepository(database)
    semantic = SemanticRepository(database)

    message_id = episodic.add_message(
        "user",
        "Mi perra Kenya pesa 16 kilos.",
    )

    observation_id = semantic.add_observation(
        "Kenya pesa 16 kilos.",
        evidence_message_ids=[message_id],
    )

    repository = SemanticEmbeddingRepository(database)

    repository.save(
        observation_id,
        "bge-m3",
        [1.0, 0.0],
    )

    results = await recall.recall(
        "Cuanto pesa Kenya?"
    )

    assert len(results) == 1

    result = results[0]

    assert result["observation_id"] == observation_id
    assert result["users_id"] == database.user_id
    assert result["content"] == "Kenya pesa 16 kilos."
    assert result["created_at"]
    assert result["score"] > 0

    assert len(result["evidence"]) == 1

    evidence = result["evidence"][0]

    assert evidence["id"] == message_id
    assert evidence["role"] == "user"

    assert evidence["content"] == (
        "Mi perra Kenya pesa 16 kilos."
    )


@pytest.mark.asyncio
async def test_preserves_contradictory_observations(
    database,
    recall,
):

    semantic = SemanticRepository(database)

    first = semantic.add_observation(
        "Kenya pesa 16 kilos."
    )

    second = semantic.add_observation(
        "Kenya pesa 14 kilos."
    )

    results = await recall.recall(
        "Kenya"
    )

    assert len(results) == 2

    assert {
        result["observation_id"]
        for result in results
    } == {first, second}

    assert {
        result["content"]
        for result in results
    } == {
        "Kenya pesa 16 kilos.",
        "Kenya pesa 14 kilos.",
    }


@pytest.mark.asyncio
async def test_recovers_observation_without_evidence(
    database,
    recall,
):

    semantic = SemanticRepository(database)

    semantic.add_observation(
        "El usuario trabaja como programador."
    )

    results = await recall.recall(
        "programador"
    )

    assert len(results) == 1
    assert results[0]["evidence"] == []


@pytest.mark.asyncio
async def test_empty_memory(recall):

    assert await recall.recall(
        "Kenya"
    ) == []


@pytest.mark.asyncio
async def test_empty_query(recall, embeddings):

    assert await recall.recall("   ") == []

    embeddings.embed.assert_not_called()


@pytest.mark.asyncio
async def test_respects_limit(database, recall):

    semantic = SemanticRepository(database)

    for i in range(10):

        semantic.add_observation(
            f"Observacion sobre Kenya numero {i}."
        )

    results = await recall.recall(
        "Kenya",
        limit=3,
    )

    assert len(results) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -1])
async def test_invalid_limit(
    recall,
    embeddings,
    limit,
):

    with pytest.raises(
        ValueError,
        match="Recall limit must be positive",
    ):

        await recall.recall(
            "Kenya",
            limit=limit,
        )

    embeddings.embed.assert_not_called()


def test_rejects_foreign_evidence_repository(
    tmp_path,
    database,
    embeddings,
):

    other_database = MemoryDatabase(
        tmp_path / "other.db",
        str(uuid4()),
    )

    other_database.create()

    search = SemanticHybridSearch(
        SemanticVectorSearch(database),
        SemanticTextSearch(database),
    )

    with pytest.raises(
        ValueError,
        match="same memory database",
    ):

        SemanticRecall(
            embeddings,
            search,
            EvidenceRepository(other_database),
        )


@pytest.mark.asyncio
async def test_rejects_foreign_observation(recall):

    recall.search.search = Mock(
        return_value=[
            {
                "observation_id": 1,
                "users_id": str(uuid4()),
                "content": "Foreign observation",
                "score": 1.0,
            }
        ]
    )

    recall.evidence.get_messages = Mock()

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):

        await recall.recall("Kenya")

    recall.evidence.get_messages.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vectors",
    [
        [],
        [[]],
        [[1.0], [1.0]],
    ],
)
async def test_invalid_query_embedding(
    recall,
    embeddings,
    vectors,
):

    embeddings.embed.return_value = vectors

    with pytest.raises(
        RuntimeError,
        match="Unexpected query embedding",
    ):

        await recall.recall("Kenya")


@pytest.mark.asyncio
async def test_preserves_search_results(recall):

    original = {
        "observation_id": 1,
        "users_id": recall.database.user_id,
        "content": "Kenya pesa 16 kilos.",
        "score": 0.03,
    }

    recall.search.search = Mock(
        return_value=[original]
    )

    results = await recall.recall("Kenya")

    assert "evidence" in results[0]
    assert "evidence" not in original

    assert results[0]["score"] == original["score"]

@pytest.mark.asyncio
async def test_adaptive_selection_reuses_primary_evidence(database, recall):
    from celeste.memory.retrieval.selection import EpisodicSelectionSignals

    episodic = EpisodicRepository(database)
    semantic = SemanticRepository(database)
    index = SemanticEmbeddingRepository(database)
    message = episodic.add_message('user', 'Me gusta la cerámica.')
    linked = semantic.add_observation('Le gusta la cerámica.', [message])
    weak = semantic.add_observation('Tiene una bicicleta.')
    index.save(linked, 'bge-m3', [0.4, 0.916515])
    index.save(weak, 'bge-m3', [0.5, 0.866025])

    signals = EpisodicSelectionSignals(
        vector_scores={message: 0.8}, primary_ranks={message: 1},
    )
    results = await recall.recall('¿Qué afición tengo?', selection_signals=signals)
    assert [r['observation_id'] for r in results] == [linked]
    assert results[0]['evidence'][0]['id'] == message
    recall.embeddings.embed.assert_awaited_once()


@pytest.mark.asyncio
async def test_adaptive_selection_can_return_no_memories(database, recall):
    from celeste.memory.retrieval.selection import EpisodicSelectionSignals

    semantic = SemanticRepository(database)
    index = SemanticEmbeddingRepository(database)
    observation = semantic.add_observation('El usuario tiene una bicicleta.')
    index.save(observation, 'bge-m3', [0.2, 0.979796])
    assert await recall.recall('bicicleta', selection_signals=EpisodicSelectionSignals()) == []
