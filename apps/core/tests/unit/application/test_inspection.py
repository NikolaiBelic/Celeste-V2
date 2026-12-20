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

from celeste.memory.semantic.learning_repository import (
    LearningRepository,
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

@pytest.mark.asyncio
async def test_runtime_inspects_semantic_memory(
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

    result = LearningRepository(
        repository.database
    ).record_result(
        message_id,
        "La perra del usuario se llama Kenya.",
    )

    await runtime.select_user(user.id)

    page = await runtime.inspect_semantic_memory(
        user.id
    )

    assert page.user_id == user.id
    assert page.total == 1

    observation = page.observations[0]

    assert observation.id == (
        result["semantic_observations_id"]
    )

    assert observation.evidence_count == 1

    assert observation.content == (
        "La perra del usuario se llama Kenya."
    )


@pytest.mark.asyncio
async def test_runtime_inspects_semantic_evidence(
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
        "Me encanta leer.",
    )

    result = LearningRepository(
        repository.database
    ).record_result(
        message_id,
        "Al usuario le gusta leer.",
    )

    observation_id = result[
        "semantic_observations_id"
    ]

    await runtime.select_user(user.id)

    page = await runtime.inspect_semantic_evidence(
        user.id,
        observation_id,
    )

    assert page.user_id == user.id
    assert page.observation_id == observation_id
    assert page.total == 1

    assert page.messages[0].id == message_id

    assert page.messages[0].content == (
        "Me encanta leer."
    )


@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("inspect_semantic_memory", ()),
        ("inspect_semantic_evidence", (1,)),
    ],
)
@pytest.mark.asyncio
async def test_semantic_inspection_requires_active_user(
    environment,
    method,
    arguments,
):

    runtime, _ = environment

    user = await runtime.register_initial_admin(
        "Nico"
    )

    inspect = getattr(runtime, method)

    with pytest.raises(NoActiveUserError):

        await inspect(
            user.id,
            *arguments,
        )


@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("inspect_semantic_memory", ()),
        ("inspect_semantic_evidence", (1,)),
    ],
)
@pytest.mark.asyncio
async def test_semantic_inspection_rejects_session_mismatch(
    environment,
    method,
    arguments,
):

    runtime, _ = environment

    first = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(first.id)

    second = await runtime.register_user(
        "Pablo"
    )

    inspect = getattr(runtime, method)

    with pytest.raises(SessionMismatchError):

        await inspect(
            second.id,
            *arguments,
        )


@pytest.mark.asyncio
async def test_semantic_inspection_isolates_memories(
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

    for user, pet in [
        (first, "Kenya"),
        (second, "Coco"),
    ]:

        repository = get_repository(
            settings,
            user.id,
        )

        message_id = repository.add_message(
            "user",
            f"Mi mascota se llama {pet}.",
        )

        LearningRepository(
            repository.database
        ).record_result(
            message_id,
            f"La mascota se llama {pet}.",
        )

    first_page = await runtime.inspect_semantic_memory(
        first.id
    )

    await runtime.select_user(second.id)

    second_page = await runtime.inspect_semantic_memory(
        second.id
    )

    assert first_page.user_id == first.id
    assert second_page.user_id == second.id

    assert first_page.total == 1
    assert second_page.total == 1

    assert first_page.observations[0].content == (
        "La mascota se llama Kenya."
    )

    assert second_page.observations[0].content == (
        "La mascota se llama Coco."
    )

    evidence = await runtime.inspect_semantic_evidence(
        second.id,
        second_page.observations[0].id,
    )

    assert evidence.messages[0].content == (
        "Mi mascota se llama Coco."
    )


@pytest.mark.asyncio
async def test_semantic_inspection_rejects_unknown_observation(
    environment,
):

    runtime, _ = environment

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    with pytest.raises(
        LookupError,
        match="Observation not found",
    ):

        await runtime.inspect_semantic_evidence(
            user.id,
            999,
        )


@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("inspect_semantic_memory", ()),
        ("inspect_semantic_evidence", (1,)),
    ],
)
@pytest.mark.asyncio
async def test_semantic_inspection_rejects_closed_runtime(
    environment,
    method,
    arguments,
):

    runtime, _ = environment

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    await runtime.close()

    inspect = getattr(runtime, method)

    with pytest.raises(
        RuntimeError,
        match="Application runtime is closed",
    ):

        await inspect(
            user.id,
            *arguments,
        )