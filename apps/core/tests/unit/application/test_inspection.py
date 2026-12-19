from unittest.mock import Mock

import pytest

from celeste.application.runtime import (
    create_runtime,
    NoActiveUserError,
    SessionMismatchError,
)

from celeste.config.settings import Settings

from celeste.providers.fake import FakeLLMProvider

from celeste.embeddings.ollama import (
    OllamaEmbeddingProvider,
)

from celeste.memory.database import MemoryDatabase

from celeste.memory.episodic.repository import (
    EpisodicRepository,
)


@pytest.fixture
def environment(tmp_path):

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

    return runtime, settings


def get_repository(settings, user_id):

    database = MemoryDatabase(
        settings.memory_dir / f"{user_id}.db",
        user_id,
    )

    return EpisodicRepository(database)


@pytest.mark.asyncio
async def test_inspection_requires_active_user(
    environment,
):

    runtime, _ = environment

    user = await runtime.register_initial_admin(
        "Nico"
    )

    with pytest.raises(NoActiveUserError):

        await runtime.inspect_episodic_memory(
            user.id
        )


@pytest.mark.asyncio
async def test_runtime_inspects_active_memory(
    environment,
):

    runtime, settings = environment

    user = await runtime.register_initial_admin(
        "Nico"
    )

    repository = get_repository(
        settings,
        user.id,
    )

    message_id = repository.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    await runtime.select_user(user.id)

    page = await runtime.inspect_episodic_memory(
        user.id
    )

    assert page.user_id == user.id
    assert page.total == 1

    assert page.messages[0].id == message_id

    assert page.messages[0].content == (
        "Mi perra se llama Kenya."
    )


@pytest.mark.asyncio
async def test_inspection_rejects_session_mismatch(
    environment,
):

    runtime, _ = environment

    first = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(first.id)

    second = await runtime.register_user(
        "Pablo"
    )

    with pytest.raises(SessionMismatchError):

        await runtime.inspect_episodic_memory(
            second.id
        )


@pytest.mark.asyncio
async def test_inspection_isolates_user_sessions(
    environment,
):

    runtime, settings = environment

    first = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(first.id)

    second = await runtime.register_user(
        "Pablo"
    )

    first_repository = get_repository(
        settings,
        first.id,
    )

    second_repository = get_repository(
        settings,
        second.id,
    )

    first_repository.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    second_repository.add_message(
        "user",
        "Mi perro se llama Coco.",
    )

    first_page = await runtime.inspect_episodic_memory(
        first.id
    )

    await runtime.select_user(second.id)

    second_page = await runtime.inspect_episodic_memory(
        second.id
    )

    assert first_page.user_id == first.id
    assert second_page.user_id == second.id

    assert first_page.total == 1
    assert second_page.total == 1

    assert first_page.messages[0].content == (
        "Mi perra se llama Kenya."
    )

    assert second_page.messages[0].content == (
        "Mi perro se llama Coco."
    )


@pytest.mark.asyncio
async def test_inspection_rejects_closed_runtime(
    environment,
):

    runtime, _ = environment

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    await runtime.close()

    with pytest.raises(
        RuntimeError,
        match="Application runtime is closed",
    ):

        await runtime.inspect_episodic_memory(
            user.id
        )