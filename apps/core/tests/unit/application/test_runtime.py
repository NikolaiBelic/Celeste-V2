import asyncio

from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from celeste.application.runtime import (
    ApplicationRuntime,
    create_runtime,
)

from celeste.config.settings import Settings
from celeste.core.assistant import Celeste

from celeste.providers.fake import FakeLLMProvider
from celeste.embeddings.ollama import OllamaEmbeddingProvider

from celeste.storage.central import CentralDatabase
from celeste.memory.manager import MemoryManager

from celeste.users.models import UserSetupState
from celeste.users.repository import UserRepository
from celeste.users.service import UserService


@pytest.fixture
def environment(tmp_path):

    database = CentralDatabase(
        tmp_path / "central.db"
    )

    database.initialize()

    repository = UserRepository(database)

    memory_manager = MemoryManager(
        database,
        tmp_path / "memories",
    )

    service = UserService(
        repository,
        memory_manager,
    )

    assistants = {}

    def create_assistant(user):

        assistant = Mock(spec=Celeste)

        assistant.user_id = user.id

        assistant.respond = AsyncMock(
            return_value="Fake response"
        )

        assistant.flush_learning = AsyncMock()

        assistants[user.id] = assistant

        return assistant

    factory = Mock(
        side_effect=create_assistant
    )

    runtime = ApplicationRuntime(
        service,
        factory,
    )

    return runtime, service, factory, assistants


@pytest.mark.asyncio
async def test_runtime_requires_initial_setup(environment):

    runtime, _, factory, _ = environment

    assert (
        runtime.get_setup_state()
        == UserSetupState.INITIAL_SETUP_REQUIRED
    )

    user = await runtime.register_initial_admin(
        "Nico"
    )

    assert user.is_admin

    assert (
        runtime.get_setup_state()
        == UserSetupState.READY
    )

    assert runtime.list_users() == [user]

    assert runtime.active_user is None

    factory.assert_not_called()


@pytest.mark.asyncio
async def test_runtime_rejects_chat_without_active_user(
    environment,
):

    runtime, _, _, _ = environment

    with pytest.raises(
        RuntimeError,
        match="No active user",
    ):

        await runtime.respond("Hola")


@pytest.mark.asyncio
async def test_runtime_selects_user_and_responds(
    environment,
):

    runtime, service, factory, assistants = environment

    user = service.register_initial_admin("Nico")

    selected = await runtime.select_user(user.id)

    assert selected == user
    assert runtime.active_user == user

    factory.assert_called_once_with(user)

    result = await runtime.respond(" Hola ")

    assert result == "Fake response"

    assistants[user.id].respond.assert_awaited_once_with(
        "Hola"
    )


@pytest.mark.asyncio
async def test_runtime_rejects_unknown_user(
    environment,
):

    runtime, service, factory, _ = environment

    service.register_initial_admin("Nico")

    with pytest.raises(
        LookupError,
        match="User not found",
    ):

        await runtime.select_user(str(uuid4()))

    assert runtime.active_user is None

    factory.assert_not_called()


@pytest.mark.asyncio
async def test_runtime_reuses_active_session(
    environment,
):

    runtime, service, factory, assistants = environment

    user = service.register_initial_admin("Nico")

    await runtime.select_user(user.id)
    await runtime.select_user(user.id)

    factory.assert_called_once_with(user)

    assistants[user.id].flush_learning.assert_not_awaited()


@pytest.mark.asyncio
async def test_runtime_switches_user_after_flushing_learning(
    environment,
):

    runtime, service, _, assistants = environment

    first = service.register_initial_admin("Nico")
    second = service.register_user("Laura")

    await runtime.select_user(first.id)

    await runtime.select_user(second.id)

    assistants[first.id].flush_learning.assert_awaited_once()

    assert runtime.active_user == second

    await runtime.respond("Hola")

    assistants[first.id].respond.assert_not_awaited()

    assistants[second.id].respond.assert_awaited_once_with(
        "Hola"
    )


@pytest.mark.asyncio
async def test_failed_switch_preserves_previous_session(
    environment,
):

    runtime, service, factory, assistants = environment

    first = service.register_initial_admin("Nico")
    second = service.register_user("Laura")

    await runtime.select_user(first.id)

    factory.side_effect = RuntimeError(
        "Memory unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Memory unavailable",
    ):

        await runtime.select_user(second.id)

    assert runtime.active_user == first

    await runtime.respond("Hola")

    assistants[first.id].respond.assert_awaited_once_with(
        "Hola"
    )


@pytest.mark.asyncio
async def test_runtime_blocks_switch_during_conversation(
    environment,
):

    runtime, service, _, assistants = environment

    first = service.register_initial_admin("Nico")
    second = service.register_user("Laura")

    await runtime.select_user(first.id)

    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow_response(message):

        entered.set()

        await release.wait()

        return "Response"

    assistants[first.id].respond.side_effect = (
        slow_response
    )

    conversation = asyncio.create_task(
        runtime.respond("Hola")
    )

    await asyncio.wait_for(
        entered.wait(),
        timeout=1,
    )

    switch = asyncio.create_task(
        runtime.select_user(second.id)
    )

    try:

        await asyncio.sleep(0)

        assert not switch.done()
        assert runtime.active_user == first

        assistants[first.id].flush_learning.assert_not_awaited()

    finally:

        release.set()

        await asyncio.wait_for(
            asyncio.gather(conversation, switch),
            timeout=1,
        )

    assert runtime.active_user == second

    assistants[first.id].flush_learning.assert_awaited_once()


@pytest.mark.asyncio
async def test_runtime_close_flushes_learning_once(
    environment,
):

    runtime, service, _, assistants = environment

    user = service.register_initial_admin("Nico")

    await runtime.select_user(user.id)

    await runtime.close()
    await runtime.close()

    assert runtime.is_closed
    assert runtime.active_user is None

    assistants[user.id].flush_learning.assert_awaited_once()

    with pytest.raises(
        RuntimeError,
        match="Application runtime is closed",
    ):

        await runtime.respond("Hola")


@pytest.mark.asyncio
async def test_runtime_requires_active_admin_to_register_user(
    environment,
):

    runtime, service, _, _ = environment

    admin = service.register_initial_admin("Nico")

    with pytest.raises(
        RuntimeError,
        match="An active administrator is required",
    ):

        await runtime.register_user("Laura")

    await runtime.select_user(admin.id)

    user = await runtime.register_user("Laura")

    assert not user.is_admin

    await runtime.select_user(user.id)

    with pytest.raises(
        RuntimeError,
        match="An active administrator is required",
    ):

        await runtime.register_user("Pablo")


@pytest.mark.asyncio
async def test_create_runtime_initializes_and_reuses_storage(
    tmp_path,
):

    settings = Settings(
        environment="dev",
        data_dir=tmp_path / "dev",
    )

    provider = FakeLLMProvider()

    embeddings = Mock(
        spec=OllamaEmbeddingProvider
    )

    embeddings.model = "bge-m3"

    runtime = create_runtime(
        settings,
        provider,
        embeddings,
    )

    user = await runtime.register_initial_admin("Nico")

    await runtime.select_user(user.id)

    assert runtime.active_user == user

    assert settings.database_path.is_file()

    assert (
        settings.memory_dir / f"{user.id}.db"
    ).is_file()

    await runtime.close()

    reopened = create_runtime(
        settings,
        provider,
        embeddings,
    )

    assert (
        reopened.get_setup_state()
        == UserSetupState.READY
    )

    assert reopened.list_users() == [user]

    await reopened.select_user(user.id)

    assert reopened.active_user == user

    await reopened.close()