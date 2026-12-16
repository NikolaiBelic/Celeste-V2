import pytest

from celeste.storage.database import Database
from celeste.memory.episodic.repository import ConversationRepository


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()

    return db


def test_database_initialization(database):
    connection = database.connect()

    try:
        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        assert version == 3

    finally:
        connection.close()


def test_create_conversation(database):
    repository = ConversationRepository(database)

    conversation_id = repository.create()

    assert conversation_id == 1


def test_store_and_retrieve_messages(database):
    repository = ConversationRepository(database)

    conversation_id = repository.create()

    repository.add_message(
        conversation_id, "user", "Hola, Celeste."
    )

    repository.add_message(
        conversation_id, "assistant", "Hola, Nico."
    )

    messages = repository.get_messages(conversation_id)

    assert len(messages) == 2

    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Hola, Celeste."

    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == "Hola, Nico."


def test_conversations_are_isolated(database):
    repository = ConversationRepository(database)

    first = repository.create()
    second = repository.create()

    repository.add_message(first, "user", "Mensaje A")
    repository.add_message(second, "user", "Mensaje B")

    assert len(repository.get_messages(first)) == 1
    assert len(repository.get_messages(second)) == 1

    assert repository.get_messages(first)[0]["content"] == "Mensaje A"
    assert repository.get_messages(second)[0]["content"] == "Mensaje B"


def test_messages_survive_reopening_database(database):
    repository = ConversationRepository(database)

    conversation_id = repository.create()

    repository.add_message(
        conversation_id, "user", "Me llamo Nico."
    )

    reopened_database = Database(database.path)
    reopened_repository = ConversationRepository(reopened_database)

    messages = reopened_repository.get_messages(conversation_id)

    assert len(messages) == 1
    assert messages[0]["content"] == "Me llamo Nico."

def test_get_recent_messages(database):
    repository = ConversationRepository(database)

    conversation_id = repository.create()

    for i in range(30):
        repository.add_message(
            conversation_id,
            "user",
            f"Mensaje {i + 1}",
        )

    messages = repository.get_recent_messages(
        conversation_id,
        limit=20,
    )

    assert len(messages) == 20
    assert messages[0]["content"] == "Mensaje 11"
    assert messages[-1]["content"] == "Mensaje 30"

    assert len(repository.get_messages(conversation_id)) == 30

def test_embedding_table_exists(database):
    connection = database.connect()

    try:
        table = connection.execute(
            """
            SELECT name
            FROM sqlite_schema
            WHERE type = 'table'
            AND name = 'message_embeddings'
            """
        ).fetchone()

        assert table is not None

    finally:
        connection.close()


def test_database_initialization_preserves_messages(database):
    repository = ConversationRepository(database)

    conversation_id = repository.create()

    repository.add_message(
        conversation_id,
        "user",
        "Me llamo Nico.",
    )

    database.initialize()

    messages = repository.get_messages(conversation_id)

    assert len(messages) == 1
    assert messages[0]["content"] == "Me llamo Nico."