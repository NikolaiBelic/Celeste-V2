import asyncio

from unittest.mock import Mock

import pytest

from celeste.diagnostics.context import trace_scope

from celeste.diagnostics.inference import (
    InferenceTrace,
    inference_capture_scope,
    inference_scope,
)

from celeste.lab.capture import InferenceCapture


def create_call():

    return InferenceTrace(
        category="llm",
        provider="ollama",
        model="gemma4:12b",
    )


def test_capture_collects_inference_events():

    capture = InferenceCapture()

    with inference_capture_scope(capture):

        with inference_scope("semantic_learning"):

            call = create_call()

            assert call.enabled

            call.request(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Mi perra se llama Kenya.",
                        },
                    ],
                }
            )

            with call.transport():
                pass

            call.response(
                {
                    "content": "Observation",
                    "outcome": "accepted",
                    "metrics": {
                        "prompt_tokens": 30,
                        "generated_tokens": 10,
                    },
                }
            )

    request, response = capture.events

    assert request["event"] == "llm.request"
    assert response["event"] == "llm.response"

    assert (
        request["payload"]["call_id"]
        == response["payload"]["call_id"]
    )

    assert request["payload"]["provider"] == "ollama"

    assert request["payload"]["model"] == "gemma4:12b"

    assert (
        request["payload"]["purpose"]
        == "semantic_learning"
    )

    assert response["payload"]["duration_ms"] >= 0

    assert (
        response["payload"]["metrics"]["generated_tokens"]
        == 10
    )


def test_capture_records_transport_error():

    capture = InferenceCapture()

    with inference_capture_scope(capture):

        call = create_call()

        call.request({})

        with pytest.raises(RuntimeError):

            with call.transport():

                raise RuntimeError("Provider failed")

    request, error = capture.events

    assert request["event"] == "llm.request"
    assert error["event"] == "llm.error"

    assert error["payload"]["error_type"] == "RuntimeError"


def test_capture_records_cancellation():

    capture = InferenceCapture()

    with inference_capture_scope(capture):

        call = create_call()

        call.request({})

        with pytest.raises(asyncio.CancelledError):

            with call.transport():

                raise asyncio.CancelledError()

    assert capture.events[-1]["event"] == "llm.cancelled"


def test_capture_scope_is_restored():

    capture = InferenceCapture()

    assert not create_call().enabled

    with inference_capture_scope(capture):

        assert create_call().enabled

    assert not create_call().enabled


def test_capture_scope_is_restored_after_error():

    capture = InferenceCapture()

    with pytest.raises(RuntimeError):

        with inference_capture_scope(capture):

            raise RuntimeError("Failed")

    assert not create_call().enabled


def test_regular_cognitive_trace_is_preserved():

    trace = Mock()

    with trace_scope(trace):

        call = create_call()

        call.request(
            {"messages": []}
        )

    trace.emit.assert_called_once()

    event, payload = trace.emit.call_args.args

    assert event == "llm.request"
    assert payload["model"] == "gemma4:12b"


def test_rejects_capture_inside_cognitive_trace():

    trace = Mock()

    with trace_scope(trace):

        with pytest.raises(
            RuntimeError,
            match="inside a cognitive trace",
        ):

            with inference_capture_scope(
                InferenceCapture()
            ):
                pass

    trace.emit.assert_not_called()


def test_rejects_nested_captures():

    capture = InferenceCapture()

    with inference_capture_scope(capture):

        with pytest.raises(
            RuntimeError,
            match="already active",
        ):

            with inference_capture_scope(
                InferenceCapture()
            ):
                pass


def test_capture_preserves_payload_snapshot():

    capture = InferenceCapture()

    payload = {
        "messages": [
            {
                "role": "user",
                "content": "Original",
            },
        ],
    }

    capture.emit(
        "llm.request",
        payload,
    )

    payload["messages"][0]["content"] = "Modified"

    result = capture.events

    result[0]["payload"]["messages"][0]["content"] = "Changed"

    assert (
        capture.events[0]["payload"]["messages"][0]["content"]
        == "Original"
    )


@pytest.mark.asyncio
async def test_concurrent_captures_are_isolated():

    async def execute(model):

        capture = InferenceCapture()

        with inference_capture_scope(capture):

            await asyncio.sleep(0)

            call = InferenceTrace(
                category="llm",
                provider="ollama",
                model=model,
            )

            call.request({})

            await asyncio.sleep(0)

            call.response(
                {"content": model}
            )

        return capture.events

    gemma, qwen = await asyncio.gather(
        execute("gemma4:12b"),
        execute("qwen3.5:9b"),
    )

    assert len(gemma) == 2
    assert len(qwen) == 2

    assert all(
        event["payload"]["model"] == "gemma4:12b"
        for event in gemma
    )

    assert all(
        event["payload"]["model"] == "qwen3.5:9b"
        for event in qwen
    )