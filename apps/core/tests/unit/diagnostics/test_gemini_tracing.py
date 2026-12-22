import asyncio
import json

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from celeste.diagnostics.context import trace_scope
from celeste.diagnostics.tracing import TraceRecorder

from celeste.providers.gemini import GeminiProvider


@pytest.fixture
def environment(tmp_path, monkeypatch):

    generate_content = AsyncMock(
        return_value=SimpleNamespace(
            text="Hola, Nico.",
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=20,
                total_token_count=120,
            ),
            candidates=[],
        )
    )

    client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content=generate_content
            )
        )
    )

    monkeypatch.setattr(
        "celeste.providers.gemini.genai.Client",
        lambda **kwargs: client,
    )

    provider = GeminiProvider(
        api_key="test-secret-api-key"
    )

    user_id = str(uuid4())

    recorder = TraceRecorder(tmp_path)

    trace = recorder.start_turn(user_id)

    return SimpleNamespace(
        provider=provider,
        generate_content=generate_content,
        trace=trace,
        path=(
            tmp_path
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


@pytest.mark.asyncio
async def test_gemini_records_request_and_response(environment):

    messages = [
        {
            "role": "system",
            "content": "Eres Celeste.",
        },
        {
            "role": "user",
            "content": "Hola.",
        },
    ]

    with trace_scope(environment.trace):

        response = await environment.provider.chat(
            messages
        )

    request, result = events(environment)

    assert request["event"] == "llm.request"

    assert result["event"] == "llm.response"

    assert request["payload"]["messages"] == messages

    assert request["payload"]["system_instruction"] == (
        "Eres Celeste."
    )

    assert result["payload"]["content"] == response

    assert result["payload"]["outcome"] == "accepted"

    assert request["payload"]["call_id"] == (
        result["payload"]["call_id"]
    )

    metrics = result["payload"]["metrics"]

    assert metrics["prompt_tokens"] == 100
    assert metrics["generated_tokens"] == 20
    assert metrics["total_tokens"] == 120
    assert metrics["cached_prompt_tokens"] is None

    assert "test-secret-api-key" not in (
        environment.path.read_text(encoding="utf-8")
    )

    environment.generate_content.assert_awaited_once()
    config = environment.generate_content.call_args.kwargs["config"]
    assert config.response_mime_type is None
    assert config.response_json_schema is None


@pytest.mark.asyncio
async def test_gemini_records_empty_response(environment):

    environment.generate_content.return_value.text = ""

    with trace_scope(environment.trace):

        with pytest.raises(RuntimeError):

            await environment.provider.chat([])

    response = events(environment)[-1]

    assert response["event"] == "llm.response"

    assert response["payload"]["outcome"] == "empty"


@pytest.mark.asyncio
async def test_gemini_records_provider_error(environment):

    environment.generate_content.side_effect = (
        RuntimeError("Provider failed")
    )

    with trace_scope(environment.trace):

        with pytest.raises(RuntimeError):

            await environment.provider.chat([])

    failure = events(environment)[-1]

    assert failure["event"] == "llm.error"

    assert failure["payload"]["error_type"] == "RuntimeError"


@pytest.mark.asyncio
async def test_gemini_records_cancellation(environment):

    environment.generate_content.side_effect = (
        asyncio.CancelledError()
    )

    with trace_scope(environment.trace):

        with pytest.raises(asyncio.CancelledError):

            await environment.provider.chat([])

    assert events(environment)[-1]["event"] == (
        "llm.cancelled"
    )


@pytest.mark.asyncio
async def test_gemini_handles_missing_usage_metadata(environment):

    environment.generate_content.return_value = (
        SimpleNamespace(text="Hola.")
    )

    with trace_scope(environment.trace):

        await environment.provider.chat([])

    metrics = events(environment)[-1]["payload"]["metrics"]

    assert all(
        value is None
        for value in metrics.values()
    )


@pytest.mark.asyncio
async def test_gemini_without_tracing(environment):

    assert await environment.provider.chat(
        [
            {
                "role": "user",
                "content": "Hola.",
            }
        ]
    ) == "Hola, Nico."

    assert events(environment) == []


@pytest.mark.asyncio
async def test_gemini_records_structured_request(environment):

    schema = {"type": "object", "properties": {"observation": {"type": ["string", "null"]}}}
    environment.generate_content.return_value.text = '{"observation": null}'

    with trace_scope(environment.trace):
        result = await environment.provider.chat(
            [{"role": "user", "content": "Hola"}],
            response_schema=schema,
        )

    config = environment.generate_content.call_args.kwargs["config"]
    request, _ = events(environment)

    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == schema
    assert request["payload"]["options"]["response_mime_type"] == "application/json"
    assert request["payload"]["options"]["response_json_schema"] == schema
    assert result == '{"observation": null}'
