
import pytest

from contextlib import closing

from celeste.storage.database import Database
from celeste.storage.conversations import ConversationRepository


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()

    return db


def find_messages(database, query):
    with closing(database.connect()) as connection:
        rows = connection.execute(
            """
            SELECT rowid, content
            FROM messages_fts
            WHERE messages_fts MATCH ?
            """,
            (query,),
        ).fetchall()

        return [dict(row) for row in rows]


def test_fts_table_exists(database):
    with closing(database.connect()) as connection:
        table = connection.execute(
            """
            SELECT name
            FROM sqlite_schema
            WHERE type = 'table'
              AND name = 'messages_fts'
            """
        ).fetchone()

        assert table is not None


def test_new_messages_are_indexed(database):
    repository = ConversationRepository(database)
    conversation_id = repository.create()

    message_id = repository.add_message(
        conversation_id,
        "user",
        "Mi perro se llama Kenya.",
    )

    results = find_messages(database, "Kenya")

    assert len(results) == 1
    assert results[0]["rowid"] == message_id
    assert results[0]["content"] == "Mi perro se llama Kenya."


def test_search_ignores_accents(database):
    repository = ConversationRepository(database)
    conversation_id = repository.create()

    repository.add_message(
        conversation_id,
        "user",
        "Me gusta la programación.",
    )

    results = find_messages(database, "programacion")

    assert len(results) == 1


def test_search_ignores_case(database):
    repository = ConversationRepository(database)
    conversation_id = repository.create()

    repository.add_message(
        conversation_id,
        "user",
        "Mi perro se llama Kenya.",
    )

    results = find_messages(database, "KENYA")

    assert len(results) == 1


def test_updated_messages_are_reindexed(database):
    repository = ConversationRepository(database)
    conversation_id = repository.create()

    message_id = repository.add_message(
        conversation_id,
        "user",
        "Vivo en Madrid.",
    )

    with closing(database.connect()) as connection:
        connection.execute(
            """
            UPDATE messages
            SET content = ?
            WHERE id = ?
            """,
            ("Vivo en Alicante.", message_id),
        )

        connection.commit()

    assert find_messages(database, "Madrid") == []
    assert len(find_messages(database, "Alicante")) == 1


def test_deleted_messages_are_removed_from_index(database):
    repository = ConversationRepository(database)
    conversation_id = repository.create()

    message_id = repository.add_message(
        conversation_id,
        "user",
        "Mi perro se llama Kenya.",
    )

    with closing(database.connect()) as connection:
        connection.execute(
            "DELETE FROM messages WHERE id = ?",
            (message_id,),
        )

        connection.commit()

    assert find_messages(database, "Kenya") == []


def test_deleted_conversation_removes_indexed_messages(database):
    repository = ConversationRepository(database)
    conversation_id = repository.create()

    repository.add_message(
        conversation_id,
        "user",
        "Me gusta Asturias.",
    )

    with closing(database.connect()) as connection:
        connection.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,),
        )

        connection.commit()

    assert find_messages(database, "Asturias") == []


def test_search_across_conversations(database):
    repository = ConversationRepository(database)

    first = repository.create()
    second = repository.create()

    repository.add_message(
        first,
        "user",
        "Kenya pesa 16 kilos.",
    )

    repository.add_message(
        second,
        "user",
        "He llevado a Kenya al veterinario.",
    )

    results = find_messages(database, "Kenya")

    assert len(results) == 2


def test_search_returns_no_unrelated_messages(database):
    repository = ConversationRepository(database)
    conversation_id = repository.create()

    repository.add_message(
        conversation_id,
        "user",
        "Me gusta programar.",
    )

    results = find_messages(database, "Asturias")

    assert results == []



def test_migration_from_v2_indexes_existing_messages(database):
    repository = ConversationRepository(database)
    conversation_id = repository.create()

    message_id = repository.add_message(
        conversation_id,
        "user",
        "Estuve de viaje en Asturias.",
    )

    with closing(database.connect()) as connection:
        connection.executescript("""
            BEGIN;

            DROP TABLE semantic_proposal_evidence;
            DROP TABLE semantic_proposals;

            DROP TABLE semantic_evidence;
            DROP TABLE semantic_knowledge;

            DROP TRIGGER messages_fts_insert;
            DROP TRIGGER messages_fts_delete;
            DROP TRIGGER messages_fts_update;

            DROP TABLE messages_fts;

            PRAGMA user_version = 2;

            COMMIT;
        """)

    database.initialize()

    results = find_messages(database, "Asturias")

    assert len(results) == 1
    assert results[0]["rowid"] == message_id
    assert results[0]["content"] == "Estuve de viaje en Asturias."

    with closing(database.connect()) as connection:
        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        assert version == 5
