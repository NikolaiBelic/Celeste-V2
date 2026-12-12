from unittest.mock import AsyncMock, Mock

import pytest

from celeste.memory.recall import MemoryRecall


@pytest.fixture
def embeddings():
    provider = Mock()
    provider.model = "bge-m3"
    provider.embed = AsyncMock(
        return_value=[[1.0, 0.0]]
    )

    return provider


@pytest.fixture
def search():
    return Mock()


@pytest.mark.asyncio
async def test_recall_generates_query_embedding(embeddings, search):
    search.search.return_value = []

    memory = MemoryRecall(embeddings, search)

    await memory.recall("¿Cómo me llamo?")

    embeddings.embed.assert_awaited_once_with(
        ["¿Cómo me llamo?"]
    )

    search.search.assert_called_once_with(
        [1.0, 0.0],
        model="bge-m3",
        limit=3,
    )


@pytest.mark.asyncio
async def test_recall_orders_memories_chronologically(
    embeddings, search
):
    search.search.return_value = [
        {
            "message_id": 8,
            "content": "Recuerdo reciente",
            "score": 0.9,
        },
        {
            "message_id": 2,
            "content": "Recuerdo antiguo",
            "score": 0.7,
        },
        {
            "message_id": 5,
            "content": "Recuerdo intermedio",
            "score": 0.6,
        },
    ]

    memory = MemoryRecall(embeddings, search)

    results = await memory.recall("Consulta")

    assert [
        result["message_id"]
        for result in results
    ] == [2, 5, 8]


@pytest.mark.asyncio
async def test_recall_accepts_custom_limit(embeddings, search):
    search.search.return_value = []

    memory = MemoryRecall(embeddings, search)

    await memory.recall("Consulta", limit=10)

    search.search.assert_called_once_with(
        [1.0, 0.0],
        model="bge-m3",
        limit=10,
    )


@pytest.mark.asyncio
async def test_recall_handles_empty_query(embeddings, search):
    memory = MemoryRecall(embeddings, search)

    results = await memory.recall("   ")

    assert results == []

    embeddings.embed.assert_not_called()
    search.search.assert_not_called()


@pytest.mark.asyncio
async def test_recall_handles_no_results(embeddings, search):
    search.search.return_value = []

    memory = MemoryRecall(embeddings, search)

    results = await memory.recall("Consulta desconocida")

    assert results == []