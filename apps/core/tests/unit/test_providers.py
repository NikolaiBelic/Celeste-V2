from unittest.mock import AsyncMock

import pytest

from celeste.providers import Message, create_provider
from celeste.providers.fake import FakeLLMProvider
from celeste.providers.ollama import OllamaProvider


def test_factory_creates_default_ollama_provider():
    provider = create_provider()

    assert isinstance(provider, OllamaProvider)
    assert provider.model == "qwen3.5:9b"


def test_factory_accepts_custom_model():
    provider = create_provider(
        "ollama",
        model="custom-model",
    )

    assert provider.model == "custom-model"


def test_factory_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unknown provider"):
        create_provider("unknown")


def test_gemini_requires_api_key(monkeypatch):
    monkeypatch.setattr(
        "celeste.providers.gemini.load_dotenv",
        lambda: False,
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        create_provider("gemini")


@pytest.mark.asyncio
async def test_fake_provider_returns_response():
    provider = FakeLLMProvider(response="Hola, Nico.")

    messages: list[Message] = [
        {"role": "system", "content": "Eres Celeste."},
        {"role": "user", "content": "Hola."},
    ]

    response = await provider.chat(messages)

    assert response == "Hola, Nico."
    assert provider.last_messages == messages


@pytest.mark.asyncio
async def test_ollama_chat(monkeypatch):
    provider = create_provider("ollama")

    mock_chat = AsyncMock()
    mock_chat.return_value.message.content = "Hola, Nico."

    monkeypatch.setattr(provider._client, "chat", mock_chat)

    messages: list[Message] = [
        {"role": "system", "content": "Eres Celeste."},
        {"role": "user", "content": "Hola."},
    ]

    response = await provider.chat(messages)

    assert response == "Hola, Nico."

    mock_chat.assert_awaited_once_with(
        model=provider.model,
        messages=messages,
        think=provider.think,
        options={"temperature": provider.temperature},
    )


@pytest.mark.asyncio
async def test_ollama_rejects_empty_response(monkeypatch):
    provider = create_provider("ollama")

    mock_chat = AsyncMock()
    mock_chat.return_value.message.content = ""

    monkeypatch.setattr(provider._client, "chat", mock_chat)

    with pytest.raises(RuntimeError, match="empty response"):
        await provider.chat([
            {"role": "user", "content": "Hola."}
        ])