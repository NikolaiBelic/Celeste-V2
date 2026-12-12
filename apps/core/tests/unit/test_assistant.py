import pytest

from celeste.core.assistant import Celeste
from celeste.providers.fake import FakeLLMProvider
from celeste.storage.database import Database
from celeste.storage.conversations import ConversationRepository


@pytest.fixture
def repository(tmp_path):
    database = Database(tmp_path / "test.db")
    database.initialize()

    return ConversationRepository(database)


@pytest.mark.asyncio
async def test_celeste_responds_to_user(repository):
    provider = FakeLLMProvider(response="Hola, Nico.")
    celeste = Celeste(provider, repository)

    response = await celeste.respond("Hola")

    assert response == "Hola, Nico."
    assert provider.last_messages == [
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
        {"role": "user", "content": "Me llamo Nico."},
        {"role": "assistant", "content": "Encantada, Nico."},
        {"role": "user", "content": "¿Cómo me llamo?"},
    ]


@pytest.mark.asyncio
async def test_celeste_persists_messages(repository):
    provider = FakeLLMProvider(response="Hola, Nico.")
    celeste = Celeste(provider, repository)

    await celeste.respond("Hola, Celeste.")

    messages = repository.get_messages(
        celeste.conversation_id
    )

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

    conversation_id = celeste.conversation_id

    reopened_database = Database(repository.database.path)
    reopened_repository = ConversationRepository(reopened_database)

    new_provider = FakeLLMProvider(response="Te llamas Nico.")

    new_celeste = Celeste(
        new_provider,
        reopened_repository,
        conversation_id=conversation_id,
    )

    await new_celeste.respond("¿Cómo me llamo?")

    assert new_celeste.conversation_id == conversation_id

    assert new_provider.last_messages == [
        {"role": "user", "content": "Me llamo Nico."},
        {"role": "assistant", "content": "Encantada, Nico."},
        {"role": "user", "content": "¿Cómo me llamo?"},
    ]