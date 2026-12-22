import asyncio
import json

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from celeste.diagnostics.context import trace_scope
from celeste.diagnostics.tracing import TraceRecorder
from celeste.providers.ollama import OllamaProvider


@pytest.fixture
def trace(tmp_path):

    recorder = TraceRecorder(tmp_path)

    return recorder.start_turn(str(uuid4()))


def read_events(trace):

    path = (
        trace.recorder.directory
        / trace.user_id
        / "cognitive.jsonl"
    )

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]


def create_response(
    content="Hola, Nico.",
    done_reason="stop",
):

    return SimpleNamespace(
        model="gemma4:12b",
        message=SimpleNamespace(
            content=content,
            thinking=None,
        ),
        done_reason=done_reason,
        prompt_eval_count=100,
        eval_count=20,
        total_duration=2_000_000_000,
        load_duration=100_000_000,
        prompt_eval_duration=400_000_000,
        eval_duration=1_000_000_000,
    )


@pytest.mark.asyncio
async def test_records_request_and_response(
    trace,
    monkeypatch,
):

    provider = OllamaProvider(
        model="gemma4:12b",
        temperature=0.7,
        num_ctx=4096,
        keep_alive="10m",
    )

    mock_chat = AsyncMock(
        return_value=create_response()
    )

    monkeypatch.setattr(
        provider._client,
        "chat",
        mock_chat,
    )

    messages = [
        {"role": "user", "content": "Hola"},
    ]

    with trace_scope(trace):

        assert await provider.chat(messages) == (
            "Hola, Nico."
        )

    request, response = read_events(trace)

    assert request["event"] == "llm.request"
    assert response["event"] == "llm.response"

    assert request["turn_id"] == trace.turn_id
    assert response["turn_id"] == trace.turn_id

    request_payload = request["payload"]
    response_payload = response["payload"]

    assert (
        request_payload["call_id"]
        == response_payload["call_id"]
    )

    assert request_payload["messages"] == messages
    assert "format" not in request_payload
    assert "format" not in mock_chat.call_args.kwargs

    assert request_payload["options"] == {
        "temperature": 0.7,
        "num_ctx": 4096,
    }

    assert response_payload["content"] == "Hola, Nico."
    assert response_payload["outcome"] == "accepted"
    assert response_payload["done_reason"] == "stop"

    metrics = response_payload["metrics"]

    assert metrics["prompt_tokens"] == 100
    assert metrics["generated_tokens"] == 20
    assert metrics["total_duration_ms"] == 2000
    assert metrics["load_duration_ms"] == 100
    assert metrics["prompt_duration_ms"] == 400
    assert metrics["generation_duration_ms"] == 1000
    assert metrics["generation_tokens_per_second"] == 20

    assert trace.recorder.failed_events == 0


@pytest.mark.asyncio
async def test_preserves_truncated_response(
    trace,
    monkeypatch,
):

    provider = OllamaProvider(
        model="gemma4:12b",
        num_ctx=4096,
    )

    response = create_response(
        content="Respuesta incompleta...",
        done_reason="length",
    )

    response.prompt_eval_count = 4060
    response.eval_count = 35

    monkeypatch.setattr(
        provider._client,
        "chat",
        AsyncMock(return_value=response),
    )

    with trace_scope(trace):

        with pytest.raises(
            RuntimeError,
            match="truncated",
        ):

            await provider.chat([
                {"role": "user", "content": "Hola"},
            ])

    event = read_events(trace)[-1]

    assert event["event"] == "llm.response"

    payload = event["payload"]

    assert payload["outcome"] == "truncated"
    assert payload["done_reason"] == "length"

    assert payload["content"] == (
        "Respuesta incompleta..."
    )

    assert payload["metrics"]["prompt_tokens"] == 4060
    assert payload["metrics"]["generated_tokens"] == 35


@pytest.mark.asyncio
async def test_records_empty_response(
    trace,
    monkeypatch,
):

    provider = OllamaProvider("gemma4:12b")

    monkeypatch.setattr(
        provider._client,
        "chat",
        AsyncMock(
            return_value=create_response(content="")
        ),
    )

    with trace_scope(trace):

        with pytest.raises(
            RuntimeError,
            match="empty response",
        ):

            await provider.chat([
                {"role": "user", "content": "Hola"},
            ])

    event = read_events(trace)[-1]

    assert event["event"] == "llm.response"
    assert event["payload"]["outcome"] == "empty"
    assert event["payload"]["content"] == ""


@pytest.mark.asyncio
async def test_records_transport_error(
    trace,
    monkeypatch,
):

    provider = OllamaProvider("gemma4:12b")

    monkeypatch.setattr(
        provider._client,
        "chat",
        AsyncMock(
            side_effect=ConnectionError("Unavailable")
        ),
    )

    with trace_scope(trace):

        with pytest.raises(ConnectionError):

            await provider.chat([
                {"role": "user", "content": "Hola"},
            ])

    request, error = read_events(trace)

    assert request["event"] == "llm.request"
    assert error["event"] == "llm.error"

    assert error["payload"]["error_type"] == (
        "ConnectionError"
    )

    assert (
        request["payload"]["call_id"]
        == error["payload"]["call_id"]
    )


@pytest.mark.asyncio
async def test_records_cancelled_inference(
    trace,
    monkeypatch,
):

    provider = OllamaProvider("gemma4:12b")

    monkeypatch.setattr(
        provider._client,
        "chat",
        AsyncMock(
            side_effect=asyncio.CancelledError()
        ),
    )

    with trace_scope(trace):

        with pytest.raises(asyncio.CancelledError):

            await provider.chat([
                {"role": "user", "content": "Hola"},
            ])

    event = read_events(trace)[-1]

    assert event["event"] == "llm.cancelled"


@pytest.mark.asyncio
async def test_missing_metrics_are_not_invented(
    trace,
    monkeypatch,
):

    provider = OllamaProvider("gemma4:12b")

    response = SimpleNamespace(
        message=SimpleNamespace(
            content="Hola",
        ),
        done_reason="stop",
    )

    monkeypatch.setattr(
        provider._client,
        "chat",
        AsyncMock(return_value=response),
    )

    with trace_scope(trace):

        assert await provider.chat([
            {"role": "user", "content": "Hola"},
        ]) == "Hola"

    metrics = read_events(trace)[-1]["payload"]["metrics"]

    assert all(
        value is None
        for value in metrics.values()
    )

    assert trace.recorder.failed_events == 0


@pytest.mark.asyncio
async def test_records_structured_request(trace, monkeypatch):

    provider = OllamaProvider(model="gemma4:12b")
    schema = {"type": "object", "properties": {"observation": {"type": ["string", "null"]}}}
    mock_chat = AsyncMock(return_value=create_response(content='{"observation": null}'))
    monkeypatch.setattr(provider._client, "chat", mock_chat)

    with trace_scope(trace):
        response = await provider.chat(
            [{"role": "user", "content": "Hola"}],
            response_schema=schema,
        )

    request, _ = read_events(trace)
    assert request["payload"]["format"] == schema
    assert mock_chat.call_args.kwargs["format"] == schema
    assert response == '{"observation": null}'
