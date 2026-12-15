
import sqlite3

import pytest

from contextlib import closing

from celeste.storage.database import Database
from celeste.storage.conversations import ConversationRepository
from celeste.storage.semantic import SemanticRepository


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()

    return db


@pytest.fixture
def knowledge(database):
    conversations = ConversationRepository(database)
    conversation_id = conversations.create()

    original_id = conversations.add_message(
        conversation_id,
        "user",
        "Laura trabaja en una farmacia.",
    )

    update_id = conversations.add_message(
        conversation_id,
        "user",
        "Laura ha empezado a trabajar en un hospital.",
    )

    repository = SemanticRepository(database)

    knowledge_id = repository.add(
        "Laura trabaja en una farmacia.",
        [original_id],
    )

    return {
        "id": knowledge_id,
        "original_id": original_id,
        "update_id": update_id,
    }


def insert_proposal(
    connection,
    operation="ADD",
    target_id=None,
    content="Laura trabaja en un hospital.",
    status="PENDING",
    resolved_at=None,
):
    cursor = connection.execute(
        """
        INSERT INTO semantic_proposals (
            operation,
            target_id,
            content,
            status,
            created_at,
            resolved_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            operation,
            target_id,
            content,
            status,
            "2026-12-15T10:00:00+00:00",
            resolved_at,
        ),
    )

    return cursor.lastrowid


def test_proposal_tables_exist(database):
    with closing(database.connect()) as connection:
        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_schema
            WHERE type = 'table'
            AND name IN (
                'semantic_proposals',
                'semantic_proposal_evidence'
            )
            """
        ).fetchall()

        assert {row["name"] for row in rows} == {
            "semantic_proposals",
            "semantic_proposal_evidence",
        }


def test_store_pending_proposal(database):
    with closing(database.connect()) as connection:
        proposal_id = insert_proposal(connection)

        row = connection.execute(
            """
            SELECT *
            FROM semantic_proposals
            WHERE id = ?
            """,
            (proposal_id,),
        ).fetchone()

        assert row["status"] == "PENDING"
        assert row["operation"] == "ADD"
        assert row["target_id"] is None
        assert row["resolved_at"] is None


def test_invalid_operation_is_rejected(database):
    with closing(database.connect()) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            insert_proposal(
                connection,
                operation="DELETE",
            )


def test_empty_content_is_rejected(database):
    with closing(database.connect()) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            insert_proposal(
                connection,
                content="   ",
            )


def test_add_cannot_have_target(database, knowledge):
    with closing(database.connect()) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            insert_proposal(
                connection,
                operation="ADD",
                target_id=knowledge["id"],
            )


@pytest.mark.parametrize(
    "operation",
    ["UPDATE", "CORRECT", "COMPLETE", "DUPLICATE"],
)
def test_operation_requires_target(database, operation):
    with closing(database.connect()) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            insert_proposal(
                connection,
                operation=operation,
            )


@pytest.mark.parametrize(
    "operation",
    ["UPDATE", "CORRECT", "COMPLETE", "DUPLICATE"],
)
def test_operation_accepts_existing_target(
    database,
    knowledge,
    operation,
):
    with closing(database.connect()) as connection:
        proposal_id = insert_proposal(
            connection,
            operation=operation,
            target_id=knowledge["id"],
        )

        assert proposal_id is not None


def test_nonexistent_target_is_rejected(database):
    with closing(database.connect()) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            insert_proposal(
                connection,
                operation="UPDATE",
                target_id=999,
            )


def test_invalid_status_is_rejected(database):
    with closing(database.connect()) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            insert_proposal(
                connection,
                status="UNKNOWN",
            )


def test_pending_cannot_have_resolution_date(database):
    with closing(database.connect()) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            insert_proposal(
                connection,
                status="PENDING",
                resolved_at="2026-12-15T11:00:00+00:00",
            )


@pytest.mark.parametrize(
    "status",
    ["APPLIED", "REJECTED"],
)
def test_resolved_proposal_requires_date(database, status):
    with closing(database.connect()) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            insert_proposal(
                connection,
                status=status,
            )


@pytest.mark.parametrize(
    "status",
    ["APPLIED", "REJECTED"],
)
def test_resolved_proposal_accepts_date(database, status):
    with closing(database.connect()) as connection:
        proposal_id = insert_proposal(
            connection,
            status=status,
            resolved_at="2026-12-15T11:00:00+00:00",
        )

        assert proposal_id is not None


def test_proposal_supports_evidence(database, knowledge):
    with closing(database.connect()) as connection:
        proposal_id = insert_proposal(
            connection,
            operation="UPDATE",
            target_id=knowledge["id"],
        )

        connection.execute(
            """
            INSERT INTO semantic_proposal_evidence (
                proposal_id,
                message_id
            )
            VALUES (?, ?)
            """,
            (proposal_id, knowledge["update_id"]),
        )

        row = connection.execute(
            """
            SELECT message_id
            FROM semantic_proposal_evidence
            WHERE proposal_id = ?
            """,
            (proposal_id,),
        ).fetchone()

        assert row["message_id"] == knowledge["update_id"]


def test_nonexistent_evidence_is_rejected(database):
    with closing(database.connect()) as connection:
        proposal_id = insert_proposal(connection)

        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO semantic_proposal_evidence (
                    proposal_id,
                    message_id
                )
                VALUES (?, ?)
                """,
                (proposal_id, 999),
            )


def test_duplicate_evidence_is_rejected(database, knowledge):
    with closing(database.connect()) as connection:
        proposal_id = insert_proposal(connection)

        query = """
            INSERT INTO semantic_proposal_evidence (
                proposal_id,
                message_id
            )
            VALUES (?, ?)
        """

        parameters = (
            proposal_id,
            knowledge["update_id"],
        )

        connection.execute(query, parameters)

        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(query, parameters)


def test_pending_proposal_does_not_modify_knowledge(
    database,
    knowledge,
):
    repository = SemanticRepository(database)

    original = repository.get(knowledge["id"])

    with closing(database.connect()) as connection:
        insert_proposal(
            connection,
            operation="UPDATE",
            target_id=knowledge["id"],
        )

        connection.commit()

    assert repository.get(knowledge["id"]) == original
    assert len(repository.get_active()) == 1


def test_proposal_survives_reopening(database):
    with closing(database.connect()) as connection:
        proposal_id = insert_proposal(connection)
        connection.commit()

    reopened = Database(database.path)
    reopened.initialize()

    with closing(reopened.connect()) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM semantic_proposals
            WHERE id = ?
            """,
            (proposal_id,),
        ).fetchone()

        assert row["status"] == "PENDING"
        assert row["content"] == (
            "Laura trabaja en un hospital."
        )


def test_migration_from_v4_preserves_semantic_memory(
    database,
    knowledge,
):
    repository = SemanticRepository(database)

    original = repository.get(knowledge["id"])
    evidence = repository.get_evidence(knowledge["id"])

    with closing(database.connect()) as connection:
        connection.executescript("""
            BEGIN;

            DROP TABLE semantic_proposal_evidence;
            DROP TABLE semantic_proposals;

            PRAGMA user_version = 4;

            COMMIT;
        """)

    database.initialize()

    assert repository.get(knowledge["id"]) == original

    assert repository.get_evidence(
        knowledge["id"],
    ) == evidence

    with closing(database.connect()) as connection:
        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        assert version == 5

        count = connection.execute(
            "SELECT COUNT(*) FROM semantic_proposals"
        ).fetchone()[0]

        assert count == 0
