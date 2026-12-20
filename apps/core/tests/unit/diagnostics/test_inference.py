import asyncio
import json

from uuid import uuid4

import pytest

from celeste.diagnostics.context import trace_scope
from celeste.diagnostics.tracing import TraceRecorder

from celeste.diagnostics.inference import (
    InferenceTrace,
    inference_scope,
)


@pytest.fixture
def environment(tmp_path):

    user_id = str(uuid4())

    recorder = TraceRecorder(tmp_path)

    trace = recorder.start_turn(user_id)

    path = (
        tmp_path
        / user_id
        / "cognitive.jsonl"
    )

    return trace, path


def read_events(path):

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]


@pytest.mark.parametrize(
    ("category", "provider", "model"),
    [
        ("llm", "ollama", "gemma4:12b"),
        ("llm", "gemini", "test-model"),
        ("llm", "openai", "test-model"),
        ("embeddings", "ollama", "bge-m3"),
    ],
)
def test_inference_uses_common_event_contract(
    environment,
    category,
    provider,
    model,
):

    trace, path = environment

    with trace_scope(trace):

        call = InferenceTrace(
            category,
            provider,
            model,
        )

        call.request({"input": "test"})

        with call.transport():
            pass

        call.response({"output": "test"})

    request, response = read_events(path)

    assert request["event"] == f"{category}.request"

    assert response["event"] == f"{category}.response"

    assert request["payload"]["call_id"] == (
        response["payload"]["call_id"]
    )

    assert response["payload"]["provider"] == provider

    assert response["payload"]["model"] == model

    assert response["payload"]["duration_ms"] >= 0


def test_inference_records_purpose(environment):

    trace, path = environment

    with trace_scope(trace):

        with inference_scope("semantic_learning"):

            call = InferenceTrace(
                "llm",
                "ollama",
                "gemma4:12b",
            )

            call.request({})

            with call.transport():
                pass

            call.response({})

    records = read_events(path)

    assert all(
        record["payload"]["purpose"] == (
            "semantic_learning"
        )
        for record in records
    )


def test_inference_restores_previous_purpose(environment):

    trace, path = environment

    with trace_scope(trace):

        with inference_scope("conversation"):

            with inference_scope("query_planning"):

                InferenceTrace(
                    "llm",
                    "ollama",
                    "test",
                ).request({})

            InferenceTrace(
                "llm",
                "ollama",
                "test",
            ).request({})

        InferenceTrace(
            "llm",
            "ollama",
            "test",
        ).request({})

    assert [
        record["payload"]["purpose"]
        for record in read_events(path)
    ] == [
        "query_planning",
        "conversation",
        "unspecified",
    ]


@pytest.mark.asyncio
async def test_inference_purpose_is_task_local(environment):

    trace, path = environment

    async def execute(purpose):

        with inference_scope(purpose):

            await asyncio.sleep(0)

            InferenceTrace(
                "llm",
                "ollama",
                "test",
            ).request({})

    with trace_scope(trace):

        await asyncio.gather(
            execute("conversation"),
            execute("semantic_learning"),
        )

    assert {
        record["payload"]["purpose"]
        for record in read_events(path)
    } == {
        "conversation",
        "semantic_learning",
    }


def test_inference_records_transport_error(environment):

    trace, path = environment

    with trace_scope(trace):

        call = InferenceTrace(
            "llm",
            "ollama",
            "test",
        )

        call.request({})

        with pytest.raises(RuntimeError):

            with call.transport():

                raise RuntimeError("Unavailable")

    request, error = read_events(path)

    assert error["event"] == "llm.error"

    assert error["payload"]["call_id"] == (
        request["payload"]["call_id"]
    )

    assert error["payload"]["error_type"] == (
        "RuntimeError"
    )


def test_inference_records_cancellation(environment):

    trace, path = environment

    with trace_scope(trace):

        call = InferenceTrace(
            "embeddings",
            "ollama",
            "test",
        )

        call.request({})

        with pytest.raises(asyncio.CancelledError):

            with call.transport():

                raise asyncio.CancelledError()

    request, cancelled = read_events(path)

    assert cancelled["event"] == (
        "embeddings.cancelled"
    )

    assert cancelled["payload"]["call_id"] == (
        request["payload"]["call_id"]
    )


def test_inference_without_tracing():

    call = InferenceTrace(
        "llm",
        "ollama",
        "test",
    )

    assert call.enabled is False

    call.request({})

    with call.transport():
        pass

    call.response({})