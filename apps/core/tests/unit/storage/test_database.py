
import sqlite3

import pytest

from contextlib import closing

from celeste.storage.database import Database


EXPECTED_TABLES = {
    "users",
    "episodic_messages",
    "episodic_embeddings",
    "episodic_messages_fts",
    "semantic_observations",
    "semantic_embeddings",
    "semantic_evidence",
    "semantic_observations_fts",
}

NOW = "2026-12-16T21:00:00+00:00"


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()
    return db


@pytest.fixture
def connection(database):
    with closing(database.connect()) as conn:
        yield conn


def create_user(connection, name="Nico", is_admin=0):
    cursor = connection.execute(
        """
        INSERT INTO users (
            display_name,
            is_admin,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?)
        """,
        (name, is_admin, NOW, NOW),
    )

    return cursor.lastrowid


def create_message(connection, users_id):
    cursor = connection.execute(
        """
        INSERT INTO episodic_messages (
            users_id,
            role,
            content,
            created_at
        )
        VALUES (?, ?, ?, ?)
        """,
        (users_id, "user", "Kenya pesa 16 kilos.", NOW),
    )

    return cursor.lastrowid


def create_observation(connection, users_id):
    cursor = connection.execute(
        """
        INSERT INTO semantic_observations (
            users_id,
            content,
            created_at
        )
        VALUES (?, ?, ?)
        """,
        (users_id, "Kenya pesa 16 kilos.", NOW),
    )

    return cursor.lastrowid


def test_database_schema_version(connection):
    version = connection.execute(
        "PRAGMA user_version"
    ).fetchone()[0]

    assert version == 1


def test_database_required_tables(connection):
    rows = connection.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
    """).fetchall()

    tables = {row["name"] for row in rows}

    assert EXPECTED_TABLES.issubset(tables)


def test_database_integrity(connection):
    result = connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    assert result == "ok"


def test_foreign_keys_enabled(connection):
    enabled = connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0]

    assert enabled == 1


def test_foreign_key_integrity(connection):
    result = connection.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    assert result == []


def test_initialize_preserves_existing_data(database):
    with closing(database.connect()) as connection:
        create_user(connection)
        connection.commit()

    database.initialize()

    with closing(database.connect()) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM users"
        ).fetchone()[0]

        assert count == 1


def test_invalid_admin_value(connection):
    with pytest.raises(sqlite3.IntegrityError):
        create_user(connection, is_admin=2)


def test_message_requires_existing_user(connection):
    with pytest.raises(sqlite3.IntegrityError):
        create_message(connection, users_id=999)


def test_observation_requires_existing_user(connection):
    with pytest.raises(sqlite3.IntegrityError):
        create_observation(connection, users_id=999)


def test_evidence_accepts_same_user(connection):
    users_id = create_user(connection)

    message_id = create_message(connection, users_id)
    observation_id = create_observation(connection, users_id)

    connection.execute(
        """
        INSERT INTO semantic_evidence
        VALUES (?, ?)
        """,
        (observation_id, message_id),
    )

    count = connection.execute(
        "SELECT COUNT(*) FROM semantic_evidence"
    ).fetchone()[0]

    assert count == 1


def test_evidence_rejects_different_users(connection):
    first_user = create_user(connection, "Nico")
    second_user = create_user(connection, "Pablo")

    message_id = create_message(connection, second_user)
    observation_id = create_observation(
        connection,
        first_user,
    )

    with pytest.raises(
        sqlite3.IntegrityError,
        match="Invalid semantic evidence ownership",
    ):
        connection.execute(
            """
            INSERT INTO semantic_evidence
            VALUES (?, ?)
            """,
            (observation_id, message_id),
        )


def test_evidence_rejects_cross_user_update(connection):
    first_user = create_user(connection, "Nico")
    second_user = create_user(connection, "Pablo")

    message_id = create_message(connection, first_user)
    other_message_id = create_message(
        connection,
        second_user,
    )

    observation_id = create_observation(
        connection,
        first_user,
    )

    connection.execute(
        "INSERT INTO semantic_evidence VALUES (?, ?)",
        (observation_id, message_id),
    )

    with pytest.raises(
        sqlite3.IntegrityError,
        match="Invalid semantic evidence ownership",
    ):
        connection.execute(
            """
            UPDATE semantic_evidence
            SET episodic_messages_id = ?
            WHERE semantic_observations_id = ?
            """,
            (other_message_id, observation_id),
        )


def test_message_ownership_cannot_change(connection):
    first_user = create_user(connection, "Nico")
    second_user = create_user(connection, "Pablo")

    message_id = create_message(connection, first_user)

    with pytest.raises(
        sqlite3.IntegrityError,
        match="Episodic message ownership cannot be changed",
    ):
        connection.execute(
            """
            UPDATE episodic_messages
            SET users_id = ?
            WHERE id = ?
            """,
            (second_user, message_id),
        )


def test_observation_ownership_cannot_change(connection):
    first_user = create_user(connection, "Nico")
    second_user = create_user(connection, "Pablo")

    observation_id = create_observation(
        connection,
        first_user,
    )

    with pytest.raises(
        sqlite3.IntegrityError,
        match="Semantic observation ownership cannot be changed",
    ):
        connection.execute(
            """
            UPDATE semantic_observations
            SET users_id = ?
            WHERE id = ?
            """,
            (second_user, observation_id),
        )


def test_rejects_unsupported_schema_version(tmp_path):
    db = Database(tmp_path / "legacy.db")

    with closing(db.connect()) as connection:
        connection.execute("PRAGMA user_version = 3")

    with pytest.raises(
        RuntimeError,
        match="Unsupported database version",
    ):
        db.initialize()


def test_rejects_incompatible_version_one(tmp_path):
    db = Database(tmp_path / "legacy.db")

    with closing(db.connect()) as connection:
        connection.executescript("""
            CREATE TABLE conversations (
                id INTEGER PRIMARY KEY
            );

            PRAGMA user_version = 1;
        """)

    with pytest.raises(
        RuntimeError,
        match="Incompatible database schema",
    ):
        db.initialize()


def test_rejects_non_empty_unversioned_database(tmp_path):
    db = Database(tmp_path / "unknown.db")

    with closing(db.connect()) as connection:
        connection.execute("""
            CREATE TABLE unknown_data (
                id INTEGER PRIMARY KEY
            )
        """)
        connection.commit()

    with pytest.raises(
        RuntimeError,
        match="Cannot initialize a non-empty",
    ):
        db.initialize()

@pytest.mark.parametrize(
    "table,fts_table",
    [
        ("episodic_messages", "episodic_messages_fts"),
        ("semantic_observations", "semantic_observations_fts"),
    ],
)
def test_fts_synchronization(connection, table, fts_table):
    users_id = create_user(connection)

    if table == "episodic_messages":
        record_id = create_message(connection, users_id)
    else:
        record_id = create_observation(connection, users_id)

    def search(term):
        return connection.execute(
            f"""
            SELECT rowid
            FROM {fts_table}
            WHERE {fts_table} MATCH ?
            """,
            (term,),
        ).fetchall()

    # INSERT
    results = search("Kenya")

    assert len(results) == 1
    assert results[0]["rowid"] == record_id

    # UPDATE
    connection.execute(
        f"""
        UPDATE {table}
        SET content = ?
        WHERE id = ?
        """,
        ("Estoy aprendiendo ciberseguridad.", record_id),
    )

    assert search("Kenya") == []
    assert len(search("ciberseguridad")) == 1

    # DELETE
    connection.execute(
        f"DELETE FROM {table} WHERE id = ?",
        (record_id,),
    )

    assert search("ciberseguridad") == []

@pytest.fixture(
    params=["episodic", "semantic"]
)
def embedding_target(connection, request):
    users_id = create_user(connection)

    if request.param == "episodic":
        return (
            "episodic_embeddings",
            "episodic_messages_id",
            create_message(connection, users_id),
        )

    return (
        "semantic_embeddings",
        "semantic_observations_id",
        create_observation(connection, users_id),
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
    users_id = create_user(connection)

    message_id = create_message(connection, users_id)
    observation_id = create_observation(connection, users_id)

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


def test_user_with_memories_cannot_be_deleted(connection):
    users_id = create_user(connection)

    create_message(connection, users_id)
    create_observation(connection, users_id)

    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "DELETE FROM users WHERE id = ?",
            (users_id,),
        )
