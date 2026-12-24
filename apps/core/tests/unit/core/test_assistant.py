import json

import pytest

from uuid import uuid4

from celeste.core.assistant import Celeste
from celeste.core.conversation_prompt import CONVERSATION_SYSTEM_PROMPT
from celeste.providers.fake import FakeLLMProvider
from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from unittest.mock import AsyncMock, Mock


@pytest.fixture
def repository(tmp_path):
    database = MemoryDatabase(
        tmp_path / "test.db",
        str(uuid4()),
    )
    database.create()

    return EpisodicRepository(database)


@pytest.mark.asyncio
async def test_celeste_responds_to_user(repository):
    provider = FakeLLMProvider(response="Hola, Nico.")
    celeste = Celeste(provider, repository)

    response = await celeste.respond("Hola")

    assert response == "Hola, Nico."
    assert provider.last_messages == [
        {"role": "system", "content": CONVERSATION_SYSTEM_PROMPT},
        {"role": "user", "content": "Hola"}
    ]


@pytest.mark.asyncio
async def test_celeste_preserves_conversation_history(repository):
    provider = FakeLLMProvider(response="Encantada, Nico.")
    celeste = Celeste(provider, repository)

    await celeste.respond("Me llamo Nico.")

    provider.response = "Te llamas Nico."

    response = await celeste.respond("¿Cómo me llamo?")

    assert response == "Te llamas Nico."

    assert provider.last_messages == [
        {"role": "system", "content": CONVERSATION_SYSTEM_PROMPT},
        {"role": "user", "content": "Me llamo Nico."},
        {"role": "assistant", "content": "Encantada, Nico."},
        {"role": "user", "content": "¿Cómo me llamo?"},
    ]


@pytest.mark.asyncio
async def test_celeste_persists_messages(repository):
    provider = FakeLLMProvider(response="Hola, Nico.")
    celeste = Celeste(provider, repository)

    await celeste.respond("Hola, Celeste.")

    messages = repository.get_messages()

    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Hola, Celeste."
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == "Hola, Nico."


@pytest.mark.asyncio
async def test_celeste_resumes_existing_conversation(repository):
    provider = FakeLLMProvider(response="Encantada, Nico.")
    celeste = Celeste(provider, repository)

    await celeste.respond("Me llamo Nico.")

    user_id = celeste.user_id

    reopened_database = MemoryDatabase(
        repository.database.path,
        user_id,
    )
    reopened_repository = EpisodicRepository(reopened_database)

    new_provider = FakeLLMProvider(response="Te llamas Nico.")

    new_celeste = Celeste(
        new_provider,
        reopened_repository,
    )

    await new_celeste.respond("¿Cómo me llamo?")

    assert new_celeste.user_id == user_id

    assert new_provider.last_messages == [
        {"role": "system", "content": CONVERSATION_SYSTEM_PROMPT},
        {"role": "user", "content": "Me llamo Nico."},
        {"role": "assistant", "content": "Encantada, Nico."},
        {"role": "user", "content": "¿Cómo me llamo?"},
    ]

@pytest.mark.asyncio
async def test_celeste_respects_context_limit(repository):
    provider = FakeLLMProvider(response="Respuesta")
    celeste = Celeste(
        provider,
        repository,
        context_limit=4,
    )

    for i in range(5):
        await celeste.respond(f"Mensaje {i + 1}")

    await celeste.respond("Mensaje nuevo")

    assert provider.last_messages == [
        {"role": "system", "content": CONVERSATION_SYSTEM_PROMPT},
        {"role": "user", "content": "Mensaje 4"},
        {"role": "assistant", "content": "Respuesta"},
        {"role": "user", "content": "Mensaje 5"},
        {"role": "assistant", "content": "Respuesta"},
        {"role": "user", "content": "Mensaje nuevo"},
    ]

    messages = repository.get_messages()

    assert len(messages) == 12

@pytest.mark.asyncio
async def test_celeste_uses_recalled_memories(repository):
    provider = FakeLLMProvider(response="Tu perro se llama Kenya.")

    message_id = repository.add_message(
        "user",
        "Mi perro se llama Kenya.",
    )

    repository.add_message(
        "assistant", "Entendido."
    )

    memory = Mock(database=repository.database)
    memory.recall = AsyncMock(return_value=[
        {
            "message_id": message_id,
            "users_id": repository.database.user_id,
            "role": "user",
            "content": "Mi perro se llama Kenya.",
            "created_at": "2026-12-12T10:00:00+00:00",
            "score": 0.8,
        }
    ])

    celeste = Celeste(
        provider,
        repository,
        memory=memory,
        context_limit=1,
    )

    response = await celeste.respond(
        "¿Cómo se llama mi mascota?"
    )

    assert response == "Tu perro se llama Kenya."

    memory.recall.assert_awaited_once_with(
        "¿Cómo se llama mi mascota?",
        limit=3,
    )

    assert provider.last_messages[0] == {
        "role": "system", "content": CONVERSATION_SYSTEM_PROMPT,
    }
    assert provider.last_messages[1]["role"] == "system"

    assert (
        "Mi perro se llama Kenya."
        in provider.last_messages[1]["content"]
    )

    assert provider.last_messages[-1] == {
        "role": "user",
        "content": "¿Cómo se llama mi mascota?",
    }

    messages = repository.get_messages()

    assert len(messages) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("include_old_user", [True, False])
async def test_celeste_filters_old_assistant_messages_only(repository, include_old_user):
    provider = FakeLLMProvider(response="Respuesta")
    old_user = repository.add_message("user", "Me gusta la fotografía.")
    old_assistant = repository.add_message("assistant", "Supongo que tienes una cámara.")
    recent_user = repository.add_message("user", "Hablemos de otra cosa.")
    recent_assistant = repository.add_message("assistant", "Claro, dime.")

    def recalled(message_id, *, primary):
        message = repository.get_message(message_id)
        return {
            "message_id": message_id,
            "users_id": repository.database.user_id,
            "role": message["role"],
            "content": message["content"],
            "created_at": message["created_at"],
            "is_primary": primary,
        }

    recalled_messages = [
        recalled(old_assistant, primary=True),
        recalled(recent_user, primary=True),
        recalled(recent_assistant, primary=False),
    ]
    if include_old_user:
        recalled_messages.insert(0, recalled(old_user, primary=False))

    memory = Mock(database=repository.database)
    memory.recall = AsyncMock(return_value=recalled_messages)
    assistant = Celeste(provider, repository, memory=memory, context_limit=2)

    await assistant.respond("¿Qué recuerdas de mí?")

    system_messages = [m for m in provider.last_messages if m["role"] == "system"]
    assert system_messages[0] == {
        "role": "system", "content": CONVERSATION_SYSTEM_PROMPT,
    }
    if include_old_user:
        assert len(system_messages) == 2
        assert "Me gusta la fotografía." in system_messages[1]["content"]
        assert "Supongo que tienes una cámara." not in system_messages[1]["content"]
    else:
        assert len(system_messages) == 1

    assert provider.last_messages[-3:] == [
        {"role": "user", "content": "Hablemos de otra cosa."},
        {"role": "assistant", "content": "Claro, dime."},
        {"role": "user", "content": "¿Qué recuerdas de mí?"},
    ]
    assert repository.get_message(old_assistant)["content"] == "Supongo que tienes una cámara."
    assert len(repository.get_messages()) == 6


@pytest.mark.asyncio
async def test_celeste_does_not_duplicate_recent_memories(
    repository,
):
    provider = FakeLLMProvider(response="Respuesta")

    message_id = repository.add_message(
        "user",
        "Me llamo Nico.",
    )

    memory = Mock(database=repository.database)
    memory.recall = AsyncMock(return_value=[
        {
            "message_id": message_id,
            "users_id": repository.database.user_id,
            "role": "user",
            "content": "Me llamo Nico.",
            "created_at": "2026-12-12T10:00:00+00:00",
            "score": 0.9,
        }
    ])

    celeste = Celeste(
        provider,
        repository,
        memory=memory,
    )

    await celeste.respond("¿Cómo me llamo?")

    assert provider.last_messages == [
        {"role": "system", "content": CONVERSATION_SYSTEM_PROMPT},
        {"role": "user", "content": "Me llamo Nico."},
        {"role": "user", "content": "¿Cómo me llamo?"},
    ]


@pytest.mark.asyncio
async def test_celeste_handles_empty_memory_results(repository):
    provider = FakeLLMProvider(response="Hola.")

    memory = Mock(database=repository.database)
    memory.recall = AsyncMock(return_value=[])

    celeste = Celeste(
        provider,
        repository,
        memory=memory,
    )

    response = await celeste.respond("Hola")

    assert response == "Hola."

    assert provider.last_messages == [
        {"role": "system", "content": CONVERSATION_SYSTEM_PROMPT},
        {"role": "user", "content": "Hola"},
    ]

@pytest.mark.asyncio
async def test_celeste_indexes_new_message(repository):
    provider = FakeLLMProvider(response="Encantada, Nico.")

    indexer = Mock(repository=Mock(database=repository.database))
    indexer.index = AsyncMock()

    celeste = Celeste(
        provider,
        repository,
        indexer=indexer,
    )

    await celeste.respond("Me llamo Nico.")

    messages = repository.get_messages()

    assert len(messages) == 2

    indexer.index.assert_awaited_once_with(
        messages[0]["id"],
        "Me llamo Nico.",
    )


@pytest.mark.asyncio
async def test_celeste_survives_indexing_failure(repository):
    provider = FakeLLMProvider(response="Encantada, Nico.")

    indexer = Mock(repository=Mock(database=repository.database))
    indexer.index = AsyncMock(
        side_effect=RuntimeError("Indexing failed")
    )

    celeste = Celeste(
        provider,
        repository,
        indexer=indexer,
    )

    response = await celeste.respond("Me llamo Nico.")

    assert response == "Encantada, Nico."

    messages = repository.get_messages()

    assert len(messages) == 2
    assert messages[0]["content"] == "Me llamo Nico."
    assert messages[1]["content"] == "Encantada, Nico."


@pytest.mark.asyncio
async def test_celeste_survives_recall_failure(repository):
    provider = FakeLLMProvider(response="Hola, Nico.")

    memory = Mock(database=repository.database)
    memory.recall = AsyncMock(
        side_effect=RuntimeError("Memory recall failed")
    )

    celeste = Celeste(
        provider,
        repository,
        memory=memory,
    )

    response = await celeste.respond("Hola")

    assert response == "Hola, Nico."

    assert provider.last_messages == [
        {"role": "system", "content": CONVERSATION_SYSTEM_PROMPT},
        {"role": "user", "content": "Hola"}
    ]

    messages = repository.get_messages()

    assert len(messages) == 2

@pytest.mark.asyncio
async def test_celeste_isolates_user_histories(
    repository,
    tmp_path,
):

    pablo_database = MemoryDatabase(
        tmp_path / "pablo.db",
        str(uuid4()),
    )

    pablo_database.create()

    pablo_repository = EpisodicRepository(
        pablo_database
    )

    provider = FakeLLMProvider(
        response="Entendido."
    )

    nico = Celeste(provider, repository)
    pablo = Celeste(provider, pablo_repository)

    await nico.respond(
        "Mi perra se llama Kenya."
    )

    await pablo.respond(
        "Estoy estudiando medicina."
    )

    assert provider.last_messages == [
        {"role": "system", "content": CONVERSATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Estoy estudiando medicina.",
        },
    ]

    await nico.respond("¿Cómo se llama mi perra?")

    assert provider.last_messages == [
        {"role": "system", "content": CONVERSATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Mi perra se llama Kenya.",
        },
        {
            "role": "assistant",
            "content": "Entendido.",
        },
        {
            "role": "user",
            "content": "¿Cómo se llama mi perra?",
        },
    ]

    assert nico.user_id != pablo.user_id

    assert len(repository.get_messages()) == 4
    assert len(pablo_repository.get_messages()) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "component",
    ["recall", "indexer"],
)
async def test_celeste_rejects_foreign_components(
    repository,
    tmp_path,
    component,
):

    foreign_database = MemoryDatabase(
        tmp_path / "foreign.db",
        str(uuid4()),
    )

    provider = Mock()
    provider.chat = AsyncMock()

    kwargs = {}

    if component == "recall":

        kwargs["memory"] = Mock(
            database=foreign_database
        )

    else:

        kwargs["indexer"] = Mock(
            repository=Mock(
                database=foreign_database
            )
        )

    celeste = Celeste(
        provider,
        repository,
        **kwargs,
    )

    with pytest.raises(
        ValueError,
        match="same memory database",
    ):
        await celeste.respond("Hola")

    provider.chat.assert_not_called()

    assert repository.get_messages() == []


@pytest.mark.asyncio
async def test_celeste_never_sends_foreign_memory_to_llm(
    repository,
):

    provider = Mock()
    provider.chat = AsyncMock()

    message_id = repository.add_message(
        "user",
        "Recuerdo de Nico",
    )

    memory = Mock(database=repository.database)

    memory.recall = AsyncMock(return_value=[
        {
            "message_id": message_id,
            "users_id": str(uuid4()),
            "role": "user",
            "content": "Información privada de Pablo",
            "created_at": "2026-12-18T10:00:00+00:00",
            "score": 0.9,
        },
    ])

    celeste = Celeste(
        provider,
        repository,
        memory=memory,
    )

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):
        await celeste.respond("Hola")

    provider.chat.assert_not_called()

    assert len(repository.get_messages()) == 1


@pytest.mark.asyncio
async def test_celeste_does_not_hide_recall_validation_errors(
    repository,
):

    provider = Mock()
    provider.chat = AsyncMock()

    memory = Mock(database=repository.database)

    memory.recall = AsyncMock(
        side_effect=ValueError(
            "Memory does not belong to this user"
        )
    )

    celeste = Celeste(
        provider,
        repository,
        memory=memory,
    )

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):
        await celeste.respond("Hola")

    provider.chat.assert_not_called()

    assert repository.get_messages() == []

@pytest.mark.asyncio
@pytest.mark.parametrize("evidence_change", [None, "role", "content", "created_at", "id"])
async def test_celeste_uses_both_memories(repository, evidence_change):

    provider = FakeLLMProvider(
        response="Tu perra se llama Kenya."
    )

    message_id = repository.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    repository.add_message(
        "assistant",
        "Entendido.",
    )

    episodic = Mock(database=repository.database)

    episodic.recall = AsyncMock(return_value=[
        {
            "message_id": message_id,
            "users_id": repository.database.user_id,
            "role": "user",
            "content": "Mi perra se llama Kenya.",
            "created_at": "2026-12-18T10:00:00+00:00",
            "score": 0.9,
        }
    ])

    semantic = Mock(database=repository.database)

    semantic.recall = AsyncMock(return_value=[
        {
            "observation_id": 1,
            "users_id": repository.database.user_id,
            "content": "El usuario tiene una perra llamada Kenya.",
            "created_at": "2026-12-18T10:00:01+00:00",
            "score": 0.03,
            "evidence": [
                {
                    "id": message_id,
                    "role": "user",
                    "content": "Mi perra se llama Kenya.",
                    "created_at": "2026-12-18T10:00:00+00:00",
                }
            ],
        }
    ])

    if evidence_change is not None:
        evidence = semantic.recall.return_value[0]["evidence"][0]
        evidence[evidence_change] = {
            "role": "assistant",
            "content": "Texto diferente",
            "created_at": "2026-12-19T10:00:00+00:00",
            "id": message_id + 100,
        }[evidence_change]

    celeste = Celeste(
        provider,
        repository,
        context_limit=1,
        memory=episodic,
        semantic_memory=semantic,
    )

    await celeste.respond("Como se llama mi perra?")

    system_messages = [
        message["content"]
        for message in provider.last_messages
        if message["role"] == "system"
    ]

    assert system_messages[0] == CONVERSATION_SYSTEM_PROMPT
    assert len(system_messages) == (2 if evidence_change is None else 3)

    if evidence_change is not None:
        assert "Mi perra se llama Kenya." in system_messages[1]

    body = system_messages[-1].split("Memoria semántica:\n", 1)[1]
    knowledge = json.loads(body)
    assert knowledge[0]["content"] == "El usuario tiene una perra llamada Kenya."
    assert knowledge[0]["evidence"] == semantic.recall.return_value[0]["evidence"]
    assert body == json.dumps(knowledge, ensure_ascii=False, separators=(",", ":"))


@pytest.mark.asyncio
async def test_celeste_survives_semantic_recall_failure(
    repository,
):

    provider = FakeLLMProvider(response="Hola.")

    semantic = Mock(database=repository.database)

    semantic.recall = AsyncMock(
        side_effect=RuntimeError("Search unavailable")
    )

    celeste = Celeste(
        provider,
        repository,
        semantic_memory=semantic,
    )

    assert await celeste.respond("Hola") == "Hola."

    assert len(repository.get_messages()) == 2


@pytest.mark.asyncio
async def test_celeste_rejects_foreign_semantic_memory(
    repository,
):

    provider = Mock()
    provider.chat = AsyncMock()

    semantic = Mock(database=repository.database)

    semantic.recall = AsyncMock(return_value=[
        {
            "observation_id": 1,
            "users_id": str(uuid4()),
            "content": "Informacion privada de otro usuario",
        }
    ])

    celeste = Celeste(
        provider,
        repository,
        semantic_memory=semantic,
    )

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):

        await celeste.respond("Hola")

    provider.chat.assert_not_called()

    assert repository.get_messages() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "component",
    ["semantic_memory", "learning"],
)
async def test_celeste_rejects_foreign_semantic_components(
    repository,
    tmp_path,
    component,
):

    foreign_database = MemoryDatabase(
        tmp_path / "foreign.db",
        str(uuid4()),
    )

    provider = Mock()
    provider.chat = AsyncMock()

    celeste = Celeste(
        provider,
        repository,
        **{
            component: Mock(database=foreign_database)
        },
    )

    with pytest.raises(
        ValueError,
        match="same memory database",
    ):

        await celeste.respond("Hola")

    provider.chat.assert_not_called()

    assert repository.get_messages() == []


@pytest.mark.asyncio
async def test_celeste_learns_from_user_message(
    repository,
):

    provider = FakeLLMProvider(response="Entendido.")

    learning = Mock(database=repository.database)

    learning.learn = AsyncMock(return_value={
        "outcome": "LEARNED",
    })

    celeste = Celeste(
        provider,
        repository,
        learning=learning,
    )

    response = await celeste.respond(
        "Mi perra se llama Kenya."
    )

    assert response == "Entendido."

    await celeste.flush_learning()

    messages = repository.get_messages()

    learning.learn.assert_awaited_once_with(
        messages[0]["id"]
    )

    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"


@pytest.mark.asyncio
async def test_celeste_survives_learning_failure(
    repository,
):

    provider = FakeLLMProvider(response="Entendido.")

    learning = Mock(database=repository.database)

    learning.learn = AsyncMock(
        side_effect=RuntimeError("Extractor unavailable")
    )

    celeste = Celeste(
        provider,
        repository,
        learning=learning,
    )

    response = await celeste.respond("Me llamo Nico.")

    await celeste.flush_learning()

    assert response == "Entendido."
    assert len(repository.get_messages()) == 2


@pytest.mark.asyncio
async def test_celeste_flush_learning_is_idempotent(
    repository,
):

    provider = FakeLLMProvider(response="Entendido.")

    learning = Mock(database=repository.database)

    learning.learn = AsyncMock(return_value={
        "outcome": "SKIPPED",
    })

    celeste = Celeste(
        provider,
        repository,
        learning=learning,
    )

    await celeste.respond("Gracias.")

    await celeste.flush_learning()
    await celeste.flush_learning()

    learning.learn.assert_awaited_once()


@pytest.mark.asyncio
async def test_celeste_does_not_learn_failed_response(
    repository,
):

    provider = Mock()

    provider.chat = AsyncMock(
        side_effect=RuntimeError("Model unavailable")
    )

    learning = Mock(database=repository.database)

    learning.learn = AsyncMock()

    celeste = Celeste(
        provider,
        repository,
        learning=learning,
    )

    with pytest.raises(RuntimeError):

        await celeste.respond("Me llamo Nico.")

    await celeste.flush_learning()

    learning.learn.assert_not_called()

    assert repository.get_messages() == []


@pytest.mark.asyncio
async def test_next_turn_waits_for_previous_learning(
    repository,
):

    events = []

    async def chat(messages):

        events.append("response")

        return "Entendido."

    async def learn(message_id):

        events.append("learning")

        return {"outcome": "LEARNED"}

    provider = Mock()
    provider.chat = AsyncMock(side_effect=chat)

    learning = Mock(database=repository.database)
    learning.learn = AsyncMock(side_effect=learn)

    celeste = Celeste(
        provider,
        repository,
        learning=learning,
    )

    await celeste.respond("Primer mensaje.")
    await celeste.respond("Segundo mensaje.")

    await celeste.flush_learning()

    assert events == [
        "response",
        "learning",
        "response",
        "learning",
    ]

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shared_provider",
    [True, False],
)
async def test_celeste_query_embedding_reuse(
    repository,
    shared_provider,
):

    from celeste.memory.episodic.recall import MemoryRecall
    from celeste.memory.episodic.vector_search import VectorSearch

    from celeste.memory.semantic.recall import SemanticRecall
    from celeste.memory.semantic.vector_search import SemanticVectorSearch
    from celeste.memory.semantic.text_search import SemanticTextSearch
    from celeste.memory.semantic.hybrid_search import SemanticHybridSearch
    from celeste.memory.semantic.evidence_repository import EvidenceRepository

    database = repository.database

    embeddings = Mock()
    embeddings.model = "bge-m3"
    embeddings.embed = AsyncMock(
        return_value=[[1.0, 0.0]]
    )

    semantic_embeddings = embeddings

    if not shared_provider:

        semantic_embeddings = Mock()
        semantic_embeddings.model = "bge-m3"
        semantic_embeddings.embed = AsyncMock(
            return_value=[[1.0, 0.0]]
        )

    episodic = MemoryRecall(
        embeddings,
        VectorSearch(database),
    )

    semantic = SemanticRecall(
        semantic_embeddings,
        SemanticHybridSearch(
            SemanticVectorSearch(database),
            SemanticTextSearch(database),
        ),
        EvidenceRepository(database),
    )

    celeste = Celeste(
        FakeLLMProvider(response="Entendido."),
        repository,
        memory=episodic,
        semantic_memory=semantic,
    )

    await celeste.respond("Kenya")

    embeddings.embed.assert_awaited_once_with(
        ["Kenya"]
    )

    semantic_embeddings.embed.assert_awaited_once_with(
        ["Kenya"]
    )

    # A new turn must generate a new embedding.
    await celeste.respond("Kenya")

    assert embeddings.embed.await_count == 2
    assert semantic_embeddings.embed.await_count == 2