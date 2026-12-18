import sqlite3

import pytest

from uuid import uuid4
from contextlib import closing
from datetime import datetime, timezone

from celeste.storage.central import CentralDatabase
from celeste.storage.schema import central, memory


@pytest.fixture
def database(tmp_path):

    database = CentralDatabase(
        tmp_path / "central.db"
    )

    database.initialize()

    return database


def insert_user(connection):

    user_id = str(uuid4())
    now = datetime.now(timezone.utc).isoformat()

    connection.execute("""
        INSERT INTO users (
            id,
            display_name,
            is_admin,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        user_id,
        "Nico",
        1,
        now,
        now,
    ))

    return user_id


def insert_memory_store(
    connection,
    user_id,
    status="PROVISIONING",
):

    now = datetime.now(timezone.utc).isoformat()

    connection.execute("""
        INSERT INTO user_memory_stores (
            users_id,
            status,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?)
    """, (
        user_id,
        status,
        now,
        now,
    ))


def test_central_schema(database):

    with closing(database.connect()) as connection:

        tables = {
            row["name"]
            for row in connection.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
            """)
        }

    assert tables == central.REQUIRED_TABLES


def test_initialize_preserves_existing_data(database):

    with closing(database.connect()) as connection:

        user_id = insert_user(connection)

        insert_memory_store(
            connection,
            user_id,
        )

        connection.commit()

    database.initialize()

    with closing(database.connect()) as connection:

        user = connection.execute(
            "SELECT id FROM users"
        ).fetchone()

        store = connection.execute(
            "SELECT users_id FROM user_memory_stores"
        ).fetchone()

    assert user["id"] == user_id
    assert store["users_id"] == user_id


def test_reject_legacy_database(tmp_path):

    path = tmp_path / "legacy.db"

    with closing(sqlite3.connect(path)) as connection:

        connection.executescript("""
            CREATE TABLE conversations (
                id INTEGER PRIMARY KEY
            );

            PRAGMA user_version = 1;
        """)

    database = CentralDatabase(path)

    with pytest.raises(
        RuntimeError,
        match="Invalid database application ID",
    ):
        database.initialize()


def test_reject_memory_database(tmp_path):

    path = tmp_path / "memory.db"

    with closing(sqlite3.connect(path)) as connection:

        connection.executescript(
            memory.SCHEMA_SQL
        )

        connection.execute(
            f"PRAGMA application_id = "
            f"{memory.APPLICATION_ID}"
        )

        connection.execute(
            f"PRAGMA user_version = "
            f"{memory.SCHEMA_VERSION}"
        )

        connection.commit()

    database = CentralDatabase(path)

    with pytest.raises(
        RuntimeError,
        match="Invalid database application ID",
    ):
        database.initialize()


def test_memory_store_requires_existing_user(database):

    with closing(database.connect()) as connection:

        with pytest.raises(sqlite3.IntegrityError):

            insert_memory_store(
                connection,
                str(uuid4()),
            )


def test_user_deletion_requires_memory_cleanup(database):

    with closing(database.connect()) as connection:

        user_id = insert_user(connection)

        insert_memory_store(
            connection,
            user_id,
        )

        connection.commit()

        with pytest.raises(sqlite3.IntegrityError):

            connection.execute(
                "DELETE FROM users WHERE id = ?",
                (user_id,),
            )


def test_reject_invalid_memory_status(database):

    with closing(database.connect()) as connection:

        user_id = insert_user(connection)

        with pytest.raises(sqlite3.IntegrityError):

            insert_memory_store(
                connection,
                user_id,
                status="INVALID",
            )


def test_user_identity_is_immutable(database):

    with closing(database.connect()) as connection:

        user_id = insert_user(connection)

        connection.commit()

        with pytest.raises(
            sqlite3.IntegrityError,
            match="User identity cannot be changed",
        ):

            connection.execute("""
                UPDATE users
                SET id = ?
                WHERE id = ?
            """, (
                str(uuid4()),
                user_id,
            ))

def test_central_rejects_invalid_admin_value(tmp_path):

    import sqlite3

    from contextlib import closing
    from uuid import uuid4

    database = CentralDatabase(
        tmp_path / "central.db"
    )

    database.initialize()

    with closing(database.connect()) as connection:

        with pytest.raises(sqlite3.IntegrityError):

            connection.execute(
                """
                INSERT INTO users (
                    id,
                    display_name,
                    is_admin,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    "Nico",
                    2,
                    "2026-12-18T10:00:00+00:00",
                    "2026-12-18T10:00:00+00:00",
                ),
            )