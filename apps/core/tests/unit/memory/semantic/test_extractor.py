import json

from unittest.mock import AsyncMock, Mock

import pytest

from celeste.providers.base import LLMProvider
from celeste.memory.semantic.extractor import SemanticExtractor
from celeste.memory.semantic.prompts import EXTRACTION_INSTRUCTIONS, EXTRACTION_SCHEMA


def make_message(
    message_id,
    content,
    role="user",
):

    return {
        "id": message_id,
        "role": role,
        "content": content,
        "created_at": "2026-12-18T10:00:00+00:00",
    }


@pytest.fixture
def provider():

    provider = Mock(spec=LLMProvider)

    provider.chat = AsyncMock(
        return_value='{"observation":"Kenya pesa 16 kilos."}'
    )

    return provider


@pytest.fixture
def extractor(provider):

    return SemanticExtractor(provider)


@pytest.mark.asyncio
async def test_extracts_observation(extractor):

    result = await extractor.extract(
        make_message(
            1,
            "Mi perra Kenya pesa 16 kilos.",
        )
    )

    assert result == "Kenya pesa 16 kilos."


@pytest.mark.asyncio
async def test_uses_experimental_instructions(
    extractor,
    provider,
):

    await extractor.extract(
        make_message(
            1,
            "Mi perra pesa 16 kilos.",
        )
    )

    messages = provider.chat.call_args.args[0]

    assert provider.chat.call_args.kwargs == {"response_schema": EXTRACTION_SCHEMA}

    assert len(messages) == 1

    assert messages[0]["role"] == "user"

    assert messages[0]["content"].startswith(
        EXTRACTION_INSTRUCTIONS
    )


@pytest.mark.asyncio
async def test_passes_previous_context(
    extractor,
    provider,
):

    context = [
        make_message(
            1,
            "Hoy he llevado a Kenya al veterinario.",
        ),
        make_message(
            2,
            "Cuanto pesa ahora?",
            role="assistant",
        ),
    ]

    await extractor.extract(
        make_message(
            3,
            "Pesa 16 kilos.",
        ),
        context=context,
    )

    prompt = provider.chat.call_args.args[0][0]["content"]

    assert "CONTEXTO ANTERIOR:" in prompt
    assert "MENSAJE NUEVO:" in prompt

    assert "Usuario: Hoy he llevado" in prompt
    assert "Asistente: Cuanto pesa ahora?" in prompt
    assert "Usuario: Pesa 16 kilos." in prompt

    assert prompt.index("M001") < prompt.index("M002")
    assert prompt.index("M002") < prompt.index("M003")


def test_build_prompt_without_context(extractor):

    prompt = extractor.build_prompt(
        make_message(1, "Me llamo Nico.")
    )

    assert "CONTEXTO ANTERIOR:\n(ninguno)" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        '{"observation":null}',
        ' { "observation" : null } ',
    ],
)
async def test_irrelevant_messages_return_none(
    extractor,
    provider,
    response,
):

    provider.chat.return_value = response

    result = await extractor.extract(
        make_message(1, "Gracias.")
    )

    assert result is None


@pytest.mark.asyncio
async def test_preserves_multiple_statements(
    extractor,
    provider,
):

    observation = "Kenya pesa 16 kilos. El usuario ha llevado a Kenya al veterinario."
    provider.chat.return_value = json.dumps({"observation": observation})

    result = await extractor.extract(
        make_message(
            1,
            "Hoy he llevado a Kenya al veterinario "
            "y pesa 16 kilos.",
        )
    )

    assert result == observation


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    ["", "   "],
)
async def test_rejects_empty_response(
    extractor,
    provider,
    response,
):

    provider.chat.return_value = response

    with pytest.raises(
        ValueError,
        match="Invalid structured semantic extraction response",
    ):

        await extractor.extract(
            make_message(1, "Mensaje")
        )


@pytest.mark.asyncio
async def test_rejects_invalid_response_type(
    extractor,
    provider,
):

    provider.chat.return_value = None

    with pytest.raises(
        ValueError,
        match="Invalid semantic extraction response",
    ):

        await extractor.extract(
            make_message(1, "Mensaje")
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        "NADA",
        "No hay información nueva que conservar.",
        "NADA\nKenya pesa 16 kilos.",
        '{"observation": "NADA"}',
        '{"observation": "NADA\\nKenya pesa 16 kilos."}',
        '{"observation": ""}',
        '{"observation": "  "}',
        '{"observation": 123}',
        '{"observation": false}',
        '{"observation": []}',
        '{"observation": {}}',
        '{"observation": null, "other": true}',
        '{"observation": null, "observation": "Inventado"}',
        '{}',
        '[]',
        'null',
        '{"observation":',
        '{"observation": null} extra',
        '```json\n{"observation": null}\n```',
    ],
)
async def test_rejects_invalid_structured_response(
    extractor,
    provider,
    response,
):

    provider.chat.return_value = response

    with pytest.raises(
        ValueError,
        match="Invalid structured semantic extraction response",
    ):

        await extractor.extract(make_message(1, "Mensaje"))


@pytest.mark.asyncio
async def test_strips_observation(extractor, provider):

    provider.chat.return_value = '{"observation": "  Kenya pesa 16 kilos.  "}'

    assert await extractor.extract(make_message(1, "Mensaje")) == "Kenya pesa 16 kilos."


@pytest.mark.asyncio
async def test_rejects_assistant_as_source(
    extractor,
    provider,
):

    with pytest.raises(
        ValueError,
        match="requires a user message",
    ):

        await extractor.extract(
            make_message(
                1,
                "Kenya pesa 16 kilos.",
                role="assistant",
            )
        )

    provider.chat.assert_not_called()


@pytest.mark.asyncio
async def test_rejects_empty_user_message(
    extractor,
    provider,
):

    with pytest.raises(
        ValueError,
        match="User message cannot be empty",
    ):

        await extractor.extract(
            make_message(1, "   ")
        )

    provider.chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context_id",
    [3, 4],
)
async def test_rejects_current_or_future_context(
    extractor,
    provider,
    context_id,
):

    with pytest.raises(
        ValueError,
        match="must precede the source message",
    ):

        await extractor.extract(
            make_message(3, "Pesa 16 kilos."),
            context=[
                make_message(
                    context_id,
                    "Mensaje no permitido.",
                ),
            ],
        )

    provider.chat.assert_not_called()


@pytest.mark.asyncio
async def test_rejects_unordered_context(
    extractor,
    provider,
):

    with pytest.raises(
        ValueError,
        match="must be chronological",
    ):

        await extractor.extract(
            make_message(3, "Pesa 16 kilos."),
            context=[
                make_message(2, "Segundo mensaje."),
                make_message(1, "Primer mensaje."),
            ],
        )

    provider.chat.assert_not_called()


@pytest.mark.asyncio
async def test_propagates_provider_error(
    extractor,
    provider,
):

    provider.chat.side_effect = RuntimeError(
        "Provider unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Provider unavailable",
    ):

        await extractor.extract(
            make_message(1, "Mensaje")
        )