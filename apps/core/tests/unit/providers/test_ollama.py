from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from celeste.providers.ollama import OllamaProvider


MESSAGES = [
    {
        "role": "user",
        "content": "Hola",
    }
]


@pytest.fixture
def client():

    with patch(
        "celeste.providers.ollama.AsyncClient"
    ) as constructor:

        client = constructor.return_value

        client.chat = AsyncMock(
            return_value=SimpleNamespace(
                message=SimpleNamespace(
                    content="Respuesta correcta.",
                    thinking=None,
                ),
                done_reason="stop",
                prompt_eval_count=100,
                eval_count=20,
            )
        )

        yield client


@pytest.mark.asyncio
async def test_default_provider_configuration(client):

    provider = OllamaProvider(
        model="test-model"
    )

    result = await provider.chat(MESSAGES)

    assert result == "Respuesta correcta."

    client.chat.assert_awaited_once_with(
        model="test-model",
        messages=MESSAGES,
        think=False,
        options={
            "temperature": 0.7,
        },
    )


@pytest.mark.asyncio
async def test_learning_provider_configuration(client):

    provider = OllamaProvider(
        model="gemma4:12b",
        think=False,
        temperature=0,
        num_ctx=4096,
        num_predict=2048,
        keep_alive="10m",
    )

    await provider.chat(MESSAGES)

    client.chat.assert_awaited_once_with(
        model="gemma4:12b",
        messages=MESSAGES,
        think=False,
        options={
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 2048,
        },
        keep_alive="10m",
    )


@pytest.mark.asyncio
async def test_rejects_truncated_response(client):

    client.chat.return_value.done_reason = "length"

    client.chat.return_value.message.content = (
        "Kenya pesa"
    )

    provider = OllamaProvider(
        model="test-model"
    )

    with pytest.raises(
        RuntimeError,
        match="Ollama response was truncated",
    ):

        await provider.chat(MESSAGES)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [None, "", "   "],
)
async def test_rejects_empty_response(
    client,
    content,
):

    client.chat.return_value.message.content = content

    provider = OllamaProvider(
        model="test-model"
    )

    with pytest.raises(
        RuntimeError,
        match="Ollama returned an empty response",
    ):

        await provider.chat(MESSAGES)


@pytest.mark.asyncio
async def test_keep_alive_zero_is_preserved(client):

    provider = OllamaProvider(
        model="test-model",
        keep_alive=0,
    )

    await provider.chat(MESSAGES)

    assert client.chat.call_args.kwargs[
        "keep_alive"
    ] == 0