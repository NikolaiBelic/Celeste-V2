import json

from io import StringIO
from unittest.mock import Mock
from uuid import uuid4

import pytest

from celeste.application.runtime import create_runtime
from celeste.config.settings import Settings

from celeste.providers.fake import FakeLLMProvider
from celeste.embeddings.ollama import OllamaEmbeddingProvider

from celeste.ipc.application import create_application_server
from celeste.ipc.desktop import create_desktop_server
from celeste.ipc.server import serve_async


@pytest.fixture
def runtime(tmp_path):

    settings = Settings(
        environment="dev",
        data_dir=tmp_path / "dev",
    )

    provider = FakeLLMProvider()

    embeddings = Mock(
        spec=OllamaEmbeddingProvider
    )

    embeddings.model = "bge-m3"

    return create_runtime(
        settings,
        provider,
        embeddings,
    )


async def call(
    server,
    method,
    params=None,
):

    response, should_shutdown = (
        await server.handle_request({
            "id": "test",
            "method": method,
            "params": params or {},
        })
    )

    assert not should_shutdown

    return response


@pytest.mark.asyncio
async def test_application_reports_initial_setup(runtime):

    server = create_application_server(runtime)

    response = await call(
        server,
        "application.status",
    )

    assert response["result"] == {
        "setup_state": "initial_setup_required",
        "active_user": None,
    }

    await server.close()


@pytest.mark.asyncio
async def test_application_registers_initial_admin(runtime):

    server = create_application_server(runtime)

    response = await call(
        server,
        "users.register_initial_admin",
        {
            "display_name": "Nico",
        },
    )

    user = response["result"]["user"]

    assert user["display_name"] == "Nico"
    assert user["is_admin"] is True

    status = await call(
        server,
        "application.status",
    )

    assert status["result"] == {
        "setup_state": "ready",
        "active_user": None,
    }

    await server.close()


@pytest.mark.asyncio
async def test_application_lists_and_selects_users(runtime):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    server = create_application_server(runtime)

    response = await call(
        server,
        "users.list",
    )

    assert response["result"]["users"] == [
        {
            "id": user.id,
            "display_name": "Nico",
            "is_admin": True,
        }
    ]

    response = await call(
        server,
        "users.select",
        {
            "user_id": user.id,
        },
    )

    assert response["result"]["user"]["id"] == user.id

    status = await call(
        server,
        "application.status",
    )

    assert (
        status["result"]["active_user"]["id"]
        == user.id
    )

    await server.close()


@pytest.mark.asyncio
async def test_application_registers_additional_user(runtime):

    admin = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(admin.id)

    server = create_application_server(runtime)

    response = await call(
        server,
        "users.register",
        {
            "display_name": "Laura",
        },
    )

    user = response["result"]["user"]

    assert user["display_name"] == "Laura"
    assert user["is_admin"] is False

    assert len(runtime.list_users()) == 2

    assert runtime.active_user == admin

    await server.close()


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("users.select", {}),
        ("users.select", {"user_id": 123}),
        ("users.select", {"user_id": " "}),
        ("users.list", {"unexpected": True}),
        (
            "users.register_initial_admin",
            {"display_name": ""},
        ),
    ],
)
@pytest.mark.asyncio
async def test_application_rejects_invalid_params(
    runtime,
    method,
    params,
):

    server = create_application_server(runtime)

    response = await call(
        server,
        method,
        params,
    )

    assert response["error"]["code"] == (
        "INVALID_PARAMS"
    )

    await server.close()


@pytest.mark.asyncio
async def test_application_rejects_unknown_user(runtime):

    await runtime.register_initial_admin("Nico")

    server = create_application_server(runtime)

    response = await call(
        server,
        "users.select",
        {
            "user_id": str(uuid4()),
        },
    )

    assert response["error"]["code"] == "NOT_FOUND"

    assert runtime.active_user is None

    await server.close()


@pytest.mark.asyncio
async def test_ipc_shutdown_closes_application_runtime(runtime):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    output = StringIO()

    await serve_async(
        StringIO(
            '{"id":"1","method":"system.shutdown"}\n'
        ),
        output,
        server,
    )

    response = json.loads(
        output.getvalue()
    )

    assert response["result"]["status"] == (
        "shutting_down"
    )

    assert runtime.is_closed
    assert runtime.active_user is None


def test_desktop_rejects_prod_before_initializing_storage(
    tmp_path,
):

    settings = Settings(
        environment="prod",
        data_dir=tmp_path / "prod",
    )

    with pytest.raises(
        RuntimeError,
        match="only in DEV",
    ):

        create_desktop_server(settings)

    assert not settings.data_dir.exists()