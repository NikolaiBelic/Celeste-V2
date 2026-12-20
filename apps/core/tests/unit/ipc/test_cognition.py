from unittest.mock import Mock
from uuid import uuid4

import pytest

from celeste.config.settings import Settings

from celeste.application.runtime import create_runtime

from celeste.providers.fake import FakeLLMProvider
from celeste.embeddings.ollama import OllamaEmbeddingProvider

from celeste.diagnostics.tracing import TraceRecorder

from celeste.ipc.application import create_application_server


def build_runtime(tmp_path, environment="dev"):

    settings = Settings(
        environment=environment,
        data_dir=tmp_path / environment,
    )

    embeddings = Mock(
        spec=OllamaEmbeddingProvider
    )

    embeddings.model = "bge-m3"

    runtime = create_runtime(
        settings,
        FakeLLMProvider(),
        embeddings,
    )

    return runtime, settings


async def call(server, method, params):

    response, should_shutdown = (
        await server.handle_request({
            "id": "test",
            "method": method,
            "params": params,
        })
    )

    assert not should_shutdown

    return response


@pytest.mark.asyncio
async def test_ipc_lists_and_reads_cognitive_turns(tmp_path):

    runtime, settings = build_runtime(tmp_path)

    user = await runtime.register_initial_admin("Nico")

    await runtime.select_user(user.id)

    trace = TraceRecorder(
        settings.trace_dir
    ).start_turn(user.id)

    trace.emit(
        "turn.started",
        {"message": "Hola, Celeste."},
    )

    trace.emit(
        "turn.completed",
        {},
    )

    server = create_application_server(runtime)

    try:

        response = await call(
            server,
            "cognition.turns.list",
            {
                "user_id": user.id,
                "limit": 20,
                "before_turn_id": None,
            },
        )

        result = response["result"]

        assert result["total"] == 1

        assert (
            result["turns"][0]["turn_id"]
            == trace.turn_id
        )

        response = await call(
            server,
            "cognition.turns.get",
            {
                "user_id": user.id,
                "turn_id": trace.turn_id,
                "limit": 10,
                "after_index": 0,
            },
        )

        assert response["result"]["total"] == 2

        assert (
            response["result"]["events"][0]["record"]["event"]
            == "turn.started"
        )

    finally:

        await server.close()


@pytest.mark.asyncio
async def test_ipc_rejects_missing_active_user(tmp_path):

    runtime, _ = build_runtime(tmp_path)

    server = create_application_server(runtime)

    try:

        response = await call(
            server,
            "cognition.turns.list",
            {
                "user_id": str(uuid4()),
                "limit": 20,
                "before_turn_id": None,
            },
        )

        assert response["error"]["code"] == (
            "NO_ACTIVE_USER"
        )

    finally:

        await server.close()


@pytest.mark.asyncio
async def test_ipc_rejects_different_user(tmp_path):

    runtime, _ = build_runtime(tmp_path)

    user = await runtime.register_initial_admin("Nico")

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    try:

        response = await call(
            server,
            "cognition.turns.list",
            {
                "user_id": str(uuid4()),
                "limit": 20,
                "before_turn_id": None,
            },
        )

        assert response["error"]["code"] == (
            "SESSION_MISMATCH"
        )

    finally:

        await server.close()


@pytest.mark.asyncio
async def test_ipc_rejects_cognition_in_prod(tmp_path):

    runtime, _ = build_runtime(
        tmp_path,
        environment="prod",
    )

    user = await runtime.register_initial_admin("Nico")

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    try:

        response = await call(
            server,
            "cognition.turns.list",
            {
                "user_id": user.id,
                "limit": 20,
                "before_turn_id": None,
            },
        )

        assert response["error"]["code"] == (
            "COGNITION_UNAVAILABLE"
        )

    finally:

        await server.close()


@pytest.mark.asyncio
async def test_ipc_returns_not_found_for_unknown_turn(tmp_path):

    runtime, _ = build_runtime(tmp_path)

    user = await runtime.register_initial_admin("Nico")

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    try:

        response = await call(
            server,
            "cognition.turns.get",
            {
                "user_id": user.id,
                "turn_id": str(uuid4()),
                "limit": 10,
                "after_index": 0,
            },
        )

        assert response["error"]["code"] == (
            "NOT_FOUND"
        )

    finally:

        await server.close()