from dataclasses import replace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from celeste.application.factory import build_assistant

from celeste.core.assistant import Celeste
from celeste.providers.fake import FakeLLMProvider
from celeste.embeddings.ollama import OllamaEmbeddingProvider

from celeste.storage.central import CentralDatabase

from celeste.users.repository import UserRepository
from celeste.users.service import UserService

from celeste.memory.manager import MemoryManager


@pytest.fixture
def database(tmp_path):

    database = CentralDatabase(
        tmp_path / "central.db"
    )

    database.initialize()

    return database


@pytest.fixture
def user_repository(database):

    return UserRepository(database)


@pytest.fixture
def memory_manager(database, tmp_path):

    return MemoryManager(
        database,
        tmp_path / "memories",
    )


@pytest.fixture
def user_service(
    user_repository,
    memory_manager,
):

    return UserService(
        user_repository,
        memory_manager,
    )


@pytest.fixture
def provider():

    return FakeLLMProvider()


@pytest.fixture
def embeddings():

    embeddings = Mock(
        spec=OllamaEmbeddingProvider
    )

    embeddings.model = "bge-m3"

    embeddings.embed = AsyncMock(
        return_value=[]
    )

    return embeddings


def test_factory_builds_assistant(
    user_service,
    memory_manager,
    provider,
    embeddings,
):

    user = user_service.register_initial_admin("Nico")

    assistant = build_assistant(
        user,
        memory_manager,
        provider,
        embeddings,
    )

    assert isinstance(assistant, Celeste)

    assert assistant.user_id == user.id
    assert assistant.provider is provider

    assert assistant.memory is not None
    assert assistant.indexer is not None
    assert assistant.semantic_memory is not None
    assert assistant.learning is None

    assert assistant.context_limit == 20
    assert assistant.memory.context_selector.context_limit == 4
    assert assistant.memory_limit == 5
    assert assistant.semantic_memory_limit == 5
    assert assistant.adaptive_semantic_selection is True
    assert assistant.semantic_memory.temporal_expansion is not None

    episodic_hybrid = assistant.memory.retriever.hybrid_search
    semantic_hybrid = assistant.semantic_memory.search

    for hybrid in (episodic_hybrid, semantic_hybrid):
        assert hybrid.vector_weight == 2.0
        assert hybrid.text_weight == 1.0
        assert hybrid.text_search.filter_stopwords is True


    assert assistant.memory.database is assistant.database

    assert (
        assistant.indexer.repository.database
        is assistant.database
    )

    assert (
        assistant.semantic_memory.database
        is assistant.database
    )

    assert provider.last_messages == []

    embeddings.embed.assert_not_awaited()


def test_factory_enables_optional_learning(
    user_service,
    memory_manager,
    provider,
    embeddings,
):

    user = user_service.register_initial_admin("Nico")

    learning_provider = FakeLLMProvider()

    assistant = build_assistant(
        user,
        memory_manager,
        provider,
        embeddings,
        learning_provider=learning_provider,
    )

    assert assistant.learning is not None

    assert (
        assistant.learning.database
        is assistant.database
    )

    assert learning_provider.last_messages == []

    embeddings.embed.assert_not_awaited()


def test_factory_shares_embedding_provider(
    user_service,
    memory_manager,
    provider,
    embeddings,
):

    user = user_service.register_initial_admin("Nico")

    assistant = build_assistant(
        user,
        memory_manager,
        provider,
        embeddings,
    )

    assert assistant.memory.embeddings is embeddings

    assert (
        assistant.semantic_memory.embeddings
        is embeddings
    )


def test_factory_isolates_user_memories(
    user_service,
    memory_manager,
    provider,
    embeddings,
):

    first = user_service.register_initial_admin("Nico")
    second = user_service.register_user("Laura")

    first_assistant = build_assistant(
        first,
        memory_manager,
        provider,
        embeddings,
    )

    second_assistant = build_assistant(
        second,
        memory_manager,
        provider,
        embeddings,
    )

    assert first_assistant.user_id == first.id
    assert second_assistant.user_id == second.id

    assert (
        first_assistant.database.path
        != second_assistant.database.path
    )

    first_assistant.repository.add_message(
        "user",
        "Mi perro se llama Kenya.",
    )

    assert len(
        first_assistant.repository.get_messages()
    ) == 1

    assert (
        second_assistant.repository.get_messages()
        == []
    )


def test_factory_reopens_existing_memory(
    user_service,
    memory_manager,
    provider,
    embeddings,
):

    user = user_service.register_initial_admin("Nico")

    first_assistant = build_assistant(
        user,
        memory_manager,
        provider,
        embeddings,
    )

    first_assistant.repository.add_message(
        "user",
        "Mensaje persistente.",
    )

    second_assistant = build_assistant(
        user,
        memory_manager,
        provider,
        embeddings,
    )

    messages = second_assistant.repository.get_messages()

    assert len(messages) == 1

    assert messages[0]["content"] == (
        "Mensaje persistente."
    )

    assert (
        first_assistant.database.path
        == second_assistant.database.path
    )

    assert first_assistant is not second_assistant


def test_factory_rejects_unprovisioned_memory(
    user_repository,
    memory_manager,
    provider,
    embeddings,
):

    user = user_repository.create("Nico")

    with pytest.raises(
        RuntimeError,
        match="Memory is not available",
    ):

        build_assistant(
            user,
            memory_manager,
            provider,
            embeddings,
        )


def test_factory_rejects_unknown_user(
    user_service,
    memory_manager,
    provider,
    embeddings,
):

    user = user_service.register_initial_admin("Nico")

    unknown = replace(
        user,
        id=str(uuid4()),
    )

    with pytest.raises(
        LookupError,
        match="User memory store not found",
    ):

        build_assistant(
            unknown,
            memory_manager,
            provider,
            embeddings,
        )

@pytest.mark.asyncio
async def test_factory_adaptive_recall_uses_episodic_cosine(user_service, memory_manager, provider, embeddings):
    import json
    from celeste.memory.episodic.embedding_repository import EmbeddingRepository
    from celeste.memory.semantic.repository import SemanticRepository
    from celeste.memory.semantic.embedding_repository import SemanticEmbeddingRepository

    user = user_service.register_initial_admin('Nico')
    assistant = build_assistant(user, memory_manager, provider, embeddings)
    embeddings.embed.return_value = [[1.0, 0.0]]
    message = assistant.repository.add_message('user', 'Me gusta la cerámica.')
    EmbeddingRepository(assistant.database).save(message, 'bge-m3', [0.8, 0.6])
    semantic = SemanticRepository(assistant.database)
    linked = semantic.add_observation('Le gusta la cerámica.', [message])
    weak = semantic.add_observation('Tiene una bicicleta.')
    index = SemanticEmbeddingRepository(assistant.database)
    index.save(linked, 'bge-m3', [0.4, 0.916515])
    index.save(weak, 'bge-m3', [0.5, 0.866025])

    await assistant.respond('¿Qué afición tengo?')
    block = next(m['content'] for m in provider.last_messages if 'Memoria semántica:\n' in m['content'])
    observations = json.loads(block.split('Memoria semántica:\n', 1)[1])
    assert [o['observation_id'] for o in observations] == [linked]
    # One embedding for retrieval (shared between episodic and semantic),
    # one for indexing the new message. No second retrieval embedding.
    assert embeddings.embed.await_count == 2
