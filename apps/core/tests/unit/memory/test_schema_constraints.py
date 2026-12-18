import sqlite3

from contextlib import closing
from uuid import uuid4

import pytest

from celeste.memory.database import MemoryDatabase


NOW = "2026-12-18T10:00:00+00:00"


@pytest.fixture
def database(tmp_path):

    database = MemoryDatabase(
        tmp_path / "memory.db",
        str(uuid4()),
    )

    database.create()

    return database


@pytest.fixture
def connection(database):

    with closing(database.connect()) as connection:

        yield connection


def create_message(connection):

    cursor = connection.execute(
        '''
        INSERT INTO episodic_messages (
            role,
            content,
            created_at
        )
        VALUES (?, ?, ?)
        ''',
        ("user", "Kenya pesa 16 kilos.", NOW),
    )

    return cursor.lastrowid


def create_observation(connection):

    cursor = connection.execute(
        '''
        INSERT INTO semantic_observations (
            content,
            created_at
        )
        VALUES (?, ?)
        ''',
        ("Kenya pesa 16 kilos.", NOW),
    )

    return cursor.lastrowid


@pytest.fixture(
    params=["episodic", "semantic"]
)
def embedding_target(connection, request):

    if request.param == "episodic":
        return (
            "episodic_embeddings",
            "episodic_messages_id",
            create_message(connection),
        )

    return (
        "semantic_embeddings",
        "semantic_observations_id",
        create_observation(connection),
    )


def insert_embedding(
    connection,
    target,
    model="test-model",
    dimensions=3,
    vector=None,
):
    table, foreign_key, record_id = target

    if vector is None:
        vector = bytes(dimensions * 4)

    connection.execute(
        f"""
        INSERT INTO {table} (
            {foreign_key},
            model,
            dimensions,
            vector,
            created_at
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        (record_id, model, dimensions, vector, NOW),
    )


def test_valid_embedding(connection, embedding_target):
    insert_embedding(connection, embedding_target)

    table, _, _ = embedding_target

    count = connection.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    assert count == 1


def test_embedding_requires_positive_dimensions(
    connection,
    embedding_target,
):
    with pytest.raises(sqlite3.IntegrityError):
        insert_embedding(
            connection,
            embedding_target,
            dimensions=0,
        )


def test_embedding_rejects_invalid_vector_length(
    connection,
    embedding_target,
):
    with pytest.raises(sqlite3.IntegrityError):
        insert_embedding(
            connection,
            embedding_target,
            dimensions=3,
            vector=bytes(8),
        )


def test_embedding_rejects_duplicate_model(
    connection,
    embedding_target,
):
    insert_embedding(connection, embedding_target)

    with pytest.raises(sqlite3.IntegrityError):
        insert_embedding(connection, embedding_target)


def test_embedding_accepts_multiple_models(
    connection,
    embedding_target,
):
    insert_embedding(
        connection,
        embedding_target,
        model="model-a",
    )

    insert_embedding(
        connection,
        embedding_target,
        model="model-b",
    )

    table, _, _ = embedding_target

    count = connection.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    assert count == 2


def test_embedding_requires_existing_record(
    connection,
    embedding_target,
):
    table, foreign_key, _ = embedding_target

    invalid_target = (
        table,
        foreign_key,
        999,
    )

    with pytest.raises(sqlite3.IntegrityError):
        insert_embedding(connection, invalid_target)

@pytest.mark.parametrize(
    "parent_table,embedding_table",
    [
        ("episodic_messages", "episodic_embeddings"),
        ("semantic_observations", "semantic_embeddings"),
    ],
)
def test_dependent_records_are_deleted(
    connection,
    parent_table,
    embedding_table,
):

    message_id = create_message(connection)
    observation_id = create_observation(connection)

    connection.execute(
        "INSERT INTO semantic_evidence VALUES (?, ?)",
        (observation_id, message_id),
    )

    insert_embedding(
        connection,
        (
            "episodic_embeddings",
            "episodic_messages_id",
            message_id,
        ),
    )

    insert_embedding(
        connection,
        (
            "semantic_embeddings",
            "semantic_observations_id",
            observation_id,
        ),
    )

    if parent_table == "episodic_messages":
        record_id = message_id
        remaining_table = "semantic_observations"
        remaining_embeddings = "semantic_embeddings"
    else:
        record_id = observation_id
        remaining_table = "episodic_messages"
        remaining_embeddings = "episodic_embeddings"

    connection.execute(
        f"DELETE FROM {parent_table} WHERE id = ?",
        (record_id,),
    )

    assert connection.execute(
        "SELECT COUNT(*) FROM semantic_evidence"
    ).fetchone()[0] == 0

    assert connection.execute(
        f"SELECT COUNT(*) FROM {embedding_table}"
    ).fetchone()[0] == 0

    assert connection.execute(
        f"SELECT COUNT(*) FROM {remaining_table}"
    ).fetchone()[0] == 1

    assert connection.execute(
        f"SELECT COUNT(*) FROM {remaining_embeddings}"
    ).fetchone()[0] == 1

def test_evidence_accepts_existing_records(connection):

    message_id = create_message(connection)

    observation_id = create_observation(connection)

    connection.execute(
        """
        INSERT INTO semantic_evidence (
            semantic_observations_id,
            episodic_messages_id
        )
        VALUES (?, ?)
        """,
        (observation_id, message_id),
    )

    result = connection.execute(
        """
        SELECT COUNT(*)
        FROM semantic_evidence
        """
    ).fetchone()[0]

    assert result == 1


@pytest.mark.parametrize(
    "missing_record",
    ["message", "observation"],
)
def test_evidence_requires_existing_records(
    connection,
    missing_record,
):

    message_id = create_message(connection)

    observation_id = create_observation(connection)

    if missing_record == "message":

        message_id = 9999

    else:

        observation_id = 9999

    with pytest.raises(sqlite3.IntegrityError):

        connection.execute(
            """
            INSERT INTO semantic_evidence (
                semantic_observations_id,
                episodic_messages_id
            )
            VALUES (?, ?)
            """,
            (observation_id, message_id),
        )


def test_evidence_rejects_duplicate_relationship(
    connection,
):

    message_id = create_message(connection)

    observation_id = create_observation(connection)

    sql = """
        INSERT INTO semantic_evidence (
            semantic_observations_id,
            episodic_messages_id
        )
        VALUES (?, ?)
    """

    connection.execute(
        sql,
        (observation_id, message_id),
    )

    with pytest.raises(sqlite3.IntegrityError):

        connection.execute(
            sql,
            (observation_id, message_id),
        )

def test_memory_database_integrity(connection):

    assert connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0] == "ok"

    assert connection.execute(
        "PRAGMA foreign_key_check"
    ).fetchall() == []