
from unittest.mock import AsyncMock, Mock

import pytest

from celeste.memory.episodic.indexer import MemoryIndexer


@pytest.fixture
def embeddings():
    provider = Mock()
    provider.model = "bge-m3"
    provider.embed = AsyncMock(
        return_value=[[0.1, 0.2, 0.3]]
    )

    return provider


@pytest.fixture
def repository():
    repository = Mock()
    repository.get.return_value = None

    return repository


@pytest.mark.asyncio
async def test_index_new_message(
    embeddings,
    repository,
):
    indexer = MemoryIndexer(embeddings, repository)

    await indexer.index(
        10, 1, "Mi perra se llama Kenya."
    )

    repository.get.assert_called_once_with(
        10, 1, "bge-m3"
    )

    embeddings.embed.assert_awaited_once_with(
        ["Mi perra se llama Kenya."]
    )

    repository.save.assert_called_once_with(
        10,
        1,
        "bge-m3",
        [0.1, 0.2, 0.3],
    )


@pytest.mark.asyncio
async def test_index_skips_existing_embedding(
    embeddings,
    repository,
):
    repository.get.return_value = [0.1, 0.2, 0.3]

    indexer = MemoryIndexer(embeddings, repository)

    await indexer.index(
        10, 1, "Mensaje ya indexado"
    )

    embeddings.embed.assert_not_called()
    repository.save.assert_not_called()


@pytest.mark.asyncio
async def test_index_skips_empty_content(
    embeddings,
    repository,
):
    indexer = MemoryIndexer(embeddings, repository)

    await indexer.index(10, 1, "   ")

    repository.get.assert_not_called()
    embeddings.embed.assert_not_called()
    repository.save.assert_not_called()


@pytest.mark.asyncio
async def test_index_rejects_unexpected_embedding_count(
    embeddings,
    repository,
):
    embeddings.embed.return_value = []

    indexer = MemoryIndexer(embeddings, repository)

    with pytest.raises(RuntimeError):
        await indexer.index(10, 1, "Mensaje")

    repository.save.assert_not_called()


@pytest.mark.asyncio
async def test_index_propagates_provider_error(
    embeddings,
    repository,
):
    embeddings.embed.side_effect = RuntimeError(
        "Ollama unavailable"
    )

    indexer = MemoryIndexer(embeddings, repository)

    with pytest.raises(RuntimeError):
        await indexer.index(10, 1, "Mensaje")

    repository.save.assert_not_called()


@pytest.mark.asyncio
async def test_index_propagates_repository_error(
    embeddings,
    repository,
):
    repository.save.side_effect = ValueError(
        "Message not found for this user"
    )

    indexer = MemoryIndexer(embeddings, repository)

    with pytest.raises(
        ValueError,
        match="Message not found for this user",
    ):
        await indexer.index(10, 1, "Mensaje")
