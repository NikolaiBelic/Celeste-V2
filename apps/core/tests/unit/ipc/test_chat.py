import pytest

from celeste.application.runtime import (
    ApplicationRuntime,
)

from celeste.core.assistant import Celeste
from celeste.core.conversation_prompt import CONVERSATION_SYSTEM_PROMPT

from celeste.ipc.application import (
    create_application_server,
)

from celeste.providers.fake import FakeLLMProvider

from celeste.storage.central import CentralDatabase

from celeste.memory.manager import MemoryManager

from celeste.memory.episodic.repository import (
    EpisodicRepository,
)

from celeste.users.repository import UserRepository
from celeste.users.service import UserService


@pytest.fixture
def environment(tmp_path):

    database = CentralDatabase(
        tmp_path / "central.db"
    )

    database.initialize()

    user_repository = UserRepository(database)

    memory_manager = MemoryManager(
        database,
        tmp_path / "memories",
    )

    user_service = UserService(
        user_repository,
        memory_manager,
    )

    provider = FakeLLMProvider(
        response="Hola, Nico."
    )

    def factory(user):

        memory = memory_manager.for_user(
            user.id
        )

        repository = EpisodicRepository(
            memory
        )

        return Celeste(
            provider,
            repository,
        )

    runtime = ApplicationRuntime(
        user_service,
        factory,
    )

    return runtime, user_service, provider


async def call(
    server,
    method,
    params,
):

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
async def test_chat_respond_persists_conversation(
    environment,
):

    runtime, service, provider = environment

    user = service.register_initial_admin("Nico")

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    response = await call(
        server,
        "chat.respond",
        {
            "user_id": user.id,
            "message": "Hola, Celeste.",
        },
    )

    assert response["result"] == {
        "user_id": user.id,
        "response": "Hola, Nico.",
    }

    assert provider.last_messages == [
        {"role": "system", "content": CONVERSATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Hola, Celeste.",
        }
    ]

    history = await runtime.get_history(
        user.id
    )

    assert len(history) == 2

    assert history[0].role == "user"
    assert history[0].content == "Hola, Celeste."

    assert history[1].role == "assistant"
    assert history[1].content == "Hola, Nico."

    assert history[0].id < history[1].id

    await server.close()


@pytest.mark.asyncio
async def test_chat_history_returns_recent_messages_in_order(
    environment,
):

    runtime, service, _ = environment

    user = service.register_initial_admin("Nico")

    await runtime.select_user(user.id)

    await runtime.respond("Primer mensaje")
    await runtime.respond("Segundo mensaje")

    server = create_application_server(runtime)

    response = await call(
        server,
        "chat.history",
        {
            "user_id": user.id,
            "limit": 2,
        },
    )

    assert response["result"]["user_id"] == user.id

    messages = response["result"]["messages"]

    assert len(messages) == 2

    assert messages[0]["content"] == (
        "Segundo mensaje"
    )

    assert messages[1]["content"] == (
        "Hola, Nico."
    )

    assert messages[0]["id"] < messages[1]["id"]

    assert set(messages[0]) == {
        "id",
        "role",
        "content",
        "created_at",
    }

    await server.close()


@pytest.mark.parametrize(
    ("method", "params"),
    [
        (
            "chat.respond",
            {"message": "Mensaje equivocado"},
        ),
        (
            "chat.history",
            {"limit": 50},
        ),
    ],
)
@pytest.mark.asyncio
async def test_chat_rejects_mismatched_session(
    environment,
    method,
    params,
):

    runtime, service, provider = environment

    nico = service.register_initial_admin("Nico")
    pablo = service.register_user("Pablo")

    await runtime.select_user(pablo.id)

    server = create_application_server(runtime)

    response = await call(
        server,
        method,
        {
            "user_id": nico.id,
            **params,
        },
    )

    assert response["error"]["code"] == (
        "SESSION_MISMATCH"
    )

    assert runtime.active_user == pablo

    assert provider.last_messages == []

    assert await runtime.get_history(pablo.id) == []

    await runtime.select_user(nico.id)

    assert await runtime.get_history(nico.id) == []

    await server.close()


@pytest.mark.parametrize(
    ("method", "params"),
    [
        (
            "chat.respond",
            {"message": "Hola"},
        ),
        (
            "chat.history",
            {"limit": 50},
        ),
    ],
)
@pytest.mark.asyncio
async def test_chat_requires_active_session(
    environment,
    method,
    params,
):

    runtime, service, _ = environment

    user = service.register_initial_admin("Nico")

    server = create_application_server(runtime)

    response = await call(
        server,
        method,
        {
            "user_id": user.id,
            **params,
        },
    )

    assert response["error"]["code"] == (
        "NO_ACTIVE_USER"
    )

    await server.close()


@pytest.mark.parametrize(
    ("method", "params"),
    [
        (
            "chat.respond",
            {"message": " "},
        ),
        (
            "chat.respond",
            {},
        ),
        (
            "chat.history",
            {"limit": 0},
        ),
        (
            "chat.history",
            {"limit": 201},
        ),
        (
            "chat.history",
            {"limit": True},
        ),
        (
            "chat.history",
            {"limit": "50"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_chat_rejects_invalid_params(
    environment,
    method,
    params,
):

    runtime, service, provider = environment

    user = service.register_initial_admin("Nico")

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    response = await call(
        server,
        method,
        {
            "user_id": user.id,
            **params,
        },
    )

    assert response["error"]["code"] == (
        "INVALID_PARAMS"
    )

    assert provider.last_messages == []

    assert await runtime.get_history(user.id) == []

    await server.close()


@pytest.mark.asyncio
async def test_chat_restores_history_after_switching_users(
    environment,
):

    runtime, service, _ = environment

    nico = service.register_initial_admin("Nico")
    pablo = service.register_user("Pablo")

    await runtime.select_user(nico.id)

    await runtime.respond(
        "Mensaje de Nico",
        expected_user_id=nico.id,
    )

    await runtime.select_user(pablo.id)

    assert await runtime.get_history(pablo.id) == []

    await runtime.respond(
        "Mensaje de Pablo",
        expected_user_id=pablo.id,
    )

    await runtime.select_user(nico.id)

    history = await runtime.get_history(nico.id)

    assert len(history) == 2

    assert history[0].content == "Mensaje de Nico"

    await runtime.close()