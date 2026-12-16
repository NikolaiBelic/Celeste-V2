from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from celeste.embeddings.ollama import OllamaEmbeddingProvider


def test_default_embedding_model():
    provider = OllamaEmbeddingProvider()

    assert provider.model == "bge-m3"


def test_custom_embedding_model():
    provider = OllamaEmbeddingProvider(
        model="custom-model"
    )

    assert provider.model == "custom-model"


@pytest.mark.asyncio
async def test_generate_embeddings():
    provider = OllamaEmbeddingProvider()

    expected_vectors = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    provider.client.embed = AsyncMock(
        return_value=SimpleNamespace(
            embeddings=expected_vectors
        )
    )

    texts = [
        "Mi perro se llama Kenya.",
        "Trabajo como desarrollador.",
    ]

    vectors = await provider.embed(texts)

    assert vectors == expected_vectors

    provider.client.embed.assert_awaited_once_with(
        model="bge-m3",
        input=texts,
    )


@pytest.mark.asyncio
async def test_empty_embedding_input():
    provider = OllamaEmbeddingProvider()

    provider.client.embed = AsyncMock()

    vectors = await provider.embed([])

    assert vectors == []

    provider.client.embed.assert_not_called()