
import sqlite3

import pytest

from contextlib import closing

from celeste.storage.database import Database
from celeste.storage.conversations import ConversationRepository
from celeste.storage.embeddings import EmbeddingRepository


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()

    return db


def insert_knowledge(
    connection,
    content="El usuario vive en Alicante.",
    status="ACTIVE",
    supersedes_id=None,
):
    cursor = connection.execute(
        """
        INSERT INTO semantic_knowledge (
            content,
            status,
            supersedes_id,
            created_at
        )
        VALUES (?, ?, ?, ?)
        """,
        (
            content,
            status,
            supersedes_id,
            "2026-12-15T10:00:00+00:00",
        ),
    )

    return cursor.lastrowid


def test_semantic_tables_exist(database):
    with closing(database.connect()) as connection:
        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_schema
            WHERE type = 'table'
            AND name IN (
                'semantic_knowledge',
                'semantic_evidence'
            )
            """
        ).fetchall()

        names = {row["name"] for row in rows}

        assert names == {
            "semantic_knowledge",
            "semantic_evidence",
        }


def test_store_semantic_knowledge(database):
    with closing(database.connect()) as connection:
        knowledge_id = insert_knowledge(connection)

        connection.commit()

        row = connection.execute(
            """
            SELECT *
            FROM semantic_knowledge
            WHERE id = ?
            """,
            (knowledge_id,),
        ).fetchone()

        assert row["content"] == "El usuario vive en Alicante."
        assert row["status"] == "ACTIVE"
        assert row["supersedes_id"] is None


def test_empty_knowledge_is_rejected(database):
    with closing(database.connect()) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            insert_knowledge(
                connection,
                content="   ",
            )


def test_invalid_status_is_rejected(database):
    with closing(database.connect()) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            insert_knowledge(
                connection,
                status="UNKNOWN",
            )


@pytest.mark.parametrize(
    "status",
    [
        "ACTIVE",
        "HISTORICAL",
        "INVALIDATED",
        "COMPLETED",
    ],
)
def test_valid_knowledge_statuses(database, status):
    with closing(database.connect()) as connection:
        knowledge_id = insert_knowledge(
            connection,
            status=status,
        )

        row = connection.execute(
            """
            SELECT status
            FROM semantic_knowledge
            WHERE id = ?
            """,
            (knowledge_id,),
        ).fetchone()

        assert row["status"] == status


def test_knowledge_versions_can_be_linked(database):
    with closing(database.connect()) as connection:
        previous_id = insert_knowledge(
            connection,
            content="Nala pesa 16 kilos.",
            status="HISTORICAL",
        )

        current_id = insert_knowledge(
            connection,
            content="Nala pesa 18 kilos.",
            supersedes_id=previous_id,
        )

        rows = connection.execute(
            """
            SELECT *
            FROM semantic_knowledge
            ORDER BY id
            """
        ).fetchall()

        assert len(rows) == 2

        assert rows[0]["id"] == previous_id
        assert rows[0]["content"] == "Nala pesa 16 kilos."
        assert rows[0]["status"] == "HISTORICAL"

        assert rows[1]["id"] == current_id
        assert rows[1]["content"] == "Nala pesa 18 kilos."
        assert rows[1]["status"] == "ACTIVE"
        assert rows[1]["supersedes_id"] == previous_id


def test_nonexistent_previous_version_is_rejected(database):
    with closing(database.connect()) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            insert_knowledge(
                connection,
                supersedes_id=999,
            )


def test_self_reference_is_rejected(database):
    with closing(database.connect()) as connection:
        knowledge_id = insert_knowledge(connection)

        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                UPDATE semantic_knowledge
                SET supersedes_id = ?
                WHERE id = ?
                """,
                (knowledge_id, knowledge_id),
            )


def test_knowledge_supports_multiple_evidence_messages(database):
    repository = ConversationRepository(database)

    first_conversation = repository.create()
    second_conversation = repository.create()

    first_message = repository.add_message(
        first_conversation,
        "user",
        "Vivo en Alicante.",
    )

    second_message = repository.add_message(
        second_conversation,
        "user",
        "Mi casa está en Alicante.",
    )

    with closing(database.connect()) as connection:
        knowledge_id = insert_knowledge(connection)

        connection.executemany(
            """
            INSERT INTO semantic_evidence (
                knowledge_id,
                message_id
            )
            VALUES (?, ?)
            """,
            [
                (knowledge_id, first_message),
                (knowledge_id, second_message),
            ],
        )

        rows = connection.execute(
            """
            SELECT message_id
            FROM semantic_evidence
            WHERE knowledge_id = ?
            ORDER BY message_id
            """,
            (knowledge_id,),
        ).fetchall()

        assert [row["message_id"] for row in rows] == [
            first_message,
            second_message,
        ]


def test_nonexistent_evidence_message_is_rejected(database):
    with closing(database.connect()) as connection:
        knowledge_id = insert_knowledge(connection)

        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO semantic_evidence (
                    knowledge_id,
                    message_id
                )
                VALUES (?, ?)
                """,
                (knowledge_id, 999),
            )


def test_duplicate_evidence_is_rejected(database):
    repository = ConversationRepository(database)
    conversation_id = repository.create()

    message_id = repository.add_message(
        conversation_id,
        "user",
        "Vivo en Alicante.",
    )

    with closing(database.connect()) as connection:
        knowledge_id = insert_knowledge(connection)

        query = """
            INSERT INTO semantic_evidence (
                knowledge_id,
                message_id
            )
            VALUES (?, ?)
        """

        connection.execute(
            query,
            (knowledge_id, message_id),
        )

        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                query,
                (knowledge_id, message_id),
            )


def test_evidence_message_cannot_be_deleted(database):
    repository = ConversationRepository(database)
    conversation_id = repository.create()

    message_id = repository.add_message(
        conversation_id,
        "user",
        "Vivo en Alicante.",
    )

    with closing(database.connect()) as connection:
        knowledge_id = insert_knowledge(connection)

        connection.execute(
            """
            INSERT INTO semantic_evidence (
                knowledge_id,
                message_id
            )
            VALUES (?, ?)
            """,
            (knowledge_id, message_id),
        )

        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "DELETE FROM messages WHERE id = ?",
                (message_id,),
            )


def test_previous_knowledge_version_cannot_be_deleted(database):
    with closing(database.connect()) as connection:
        previous_id = insert_knowledge(
            connection,
            content="Nala pesa 16 kilos.",
            status="HISTORICAL",
        )

        insert_knowledge(
            connection,
            content="Nala pesa 18 kilos.",
            supersedes_id=previous_id,
        )

        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                DELETE FROM semantic_knowledge
                WHERE id = ?
                """,
                (previous_id,),
            )


def test_semantic_knowledge_survives_reopening(database):
    with closing(database.connect()) as connection:
        knowledge_id = insert_knowledge(connection)
        connection.commit()

    reopened = Database(database.path)
    reopened.initialize()

    with closing(reopened.connect()) as connection:
        row = connection.execute(
            """
            SELECT content
            FROM semantic_knowledge
            WHERE id = ?
            """,
            (knowledge_id,),
        ).fetchone()

        assert row["content"] == "El usuario vive en Alicante."


def test_migration_from_v3_preserves_existing_memory(database):
    repository = ConversationRepository(database)
    embeddings = EmbeddingRepository(database)

    conversation_id = repository.create()

    message_id = repository.add_message(
        conversation_id,
        "user",
        "Vivo en Alicante.",
    )

    embeddings.save(
        message_id,
        "test-model",
        [1.0, 0.0, 0.0],
    )

    with closing(database.connect()) as connection:
        connection.executescript("""
            BEGIN;

            DROP TABLE semantic_proposal_evidence;
            DROP TABLE semantic_proposals;

            DROP TABLE semantic_evidence;
            DROP TABLE semantic_knowledge;

            PRAGMA user_version = 3;

            COMMIT;
        """)

    database.initialize()

    messages = repository.get_messages(conversation_id)

    assert len(messages) == 1
    assert messages[0]["id"] == message_id
    assert messages[0]["content"] == "Vivo en Alicante."

    assert embeddings.get(
        message_id,
        "test-model",
    ) == [1.0, 0.0, 0.0]

    with closing(database.connect()) as connection:
        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        assert version == 5

        results = connection.execute(
            """
            SELECT rowid
            FROM messages_fts
            WHERE messages_fts MATCH ?
            """,
            ("Alicante",),
        ).fetchall()

        assert len(results) == 1
        assert results[0]["rowid"] == message_id

        count = connection.execute(
            "SELECT COUNT(*) FROM semantic_knowledge"
        ).fetchone()[0]

        assert count == 0
