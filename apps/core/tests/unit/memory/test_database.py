import sqlite3
import shutil

import pytest

from uuid import uuid4
from contextlib import closing

from celeste.memory.database import MemoryDatabase
from celeste.storage.central import CentralDatabase
from celeste.storage.schema import memory


@pytest.fixture
def database(tmp_path):

    user_id = str(uuid4())

    database = MemoryDatabase(
        tmp_path / f"{user_id}.db",
        user_id,
    )

    database.create()

    return database


def test_memory_schema(database):

    with closing(database.connect()) as connection:

        tables = {
            row["name"]
            for row in connection.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
            """)
        }

    assert memory.REQUIRED_TABLES.issubset(tables)

    assert "users" not in tables
    assert "user_memory_stores" not in tables


def test_memory_metadata(database):

    with closing(database.connect()) as connection:

        rows = connection.execute("""
            SELECT *
            FROM memory_metadata
        """).fetchall()

    assert len(rows) == 1
    assert rows[0]["id"] == 1
    assert rows[0]["users_id"] == database.user_id
    assert rows[0]["created_at"]


def test_reopen_memory(database):

    reopened = MemoryDatabase(
        database.path,
        database.user_id,
    )

    reopened.validate()


def test_reject_wrong_owner(database):

    wrong_owner = MemoryDatabase(
        database.path,
        str(uuid4()),
    )

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):
        wrong_owner.connect()


def test_owner_cannot_be_modified(database):

    with closing(database.connect()) as connection:

        with pytest.raises(
            sqlite3.IntegrityError,
            match="Memory ownership cannot be changed",
        ):

            connection.execute("""
                UPDATE memory_metadata
                SET users_id = ?
            """, (str(uuid4()),))


def test_metadata_cannot_have_multiple_rows(database):

    with closing(database.connect()) as connection:

        with pytest.raises(sqlite3.IntegrityError):

            connection.execute("""
                INSERT INTO memory_metadata (
                    id,
                    users_id,
                    created_at
                )
                VALUES (2, ?, ?)
            """, (
                str(uuid4()),
                "2026-12-17T20:00:00+00:00",
            ))


def test_reject_missing_metadata(database):

    with closing(database.connect()) as connection:

        connection.execute(
            "DELETE FROM memory_metadata"
        )

        connection.commit()

    with pytest.raises(
        RuntimeError,
        match="Invalid memory metadata",
    ):
        database.connect()


def test_missing_memory_is_not_created(tmp_path):

    user_id = str(uuid4())

    database = MemoryDatabase(
        tmp_path / "missing.db",
        user_id,
    )

    with pytest.raises(sqlite3.OperationalError):
        database.connect()

    assert not database.path.exists()


def test_existing_memory_is_not_overwritten(database):

    with closing(database.connect()) as connection:

        connection.execute("""
            INSERT INTO episodic_messages (
                role,
                content,
                created_at
            )
            VALUES ('user', ?, ?)
        """, (
            "Mi perra se llama Kenya.",
            "2026-12-17T20:00:00+00:00",
        ))

        connection.commit()

    with pytest.raises(FileExistsError):
        database.create()

    with closing(database.connect()) as connection:

        content = connection.execute("""
            SELECT content
            FROM episodic_messages
        """).fetchone()[0]

    assert content == "Mi perra se llama Kenya."


def test_reject_central_database(tmp_path):

    path = tmp_path / "central.db"

    central_database = CentralDatabase(path)

    central_database.initialize()

    database = MemoryDatabase(
        path,
        str(uuid4()),
    )

    with pytest.raises(
        RuntimeError,
        match="Invalid database application ID",
    ):
        database.connect()


def test_reject_replaced_memory_file(tmp_path):

    nico_id = str(uuid4())
    pablo_id = str(uuid4())

    nico_memory = MemoryDatabase(
        tmp_path / "nico.db",
        nico_id,
    )

    pablo_memory = MemoryDatabase(
        tmp_path / "pablo.db",
        pablo_id,
    )

    nico_memory.create()
    pablo_memory.create()

    nico_memory.validate()

    shutil.copyfile(
        pablo_memory.path,
        nico_memory.path,
    )

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):
        nico_memory.connect()


@pytest.mark.parametrize(
    "invalid_user_id",
    [
        "",
        "Nico",
        "../pablo",
        "123",
        123,
        None,
        "00000000-0000-0000-0000-000000000000",
        "A1B2C3D4-1234-4567-89AB-123456789ABC",
    ],
)
def test_reject_invalid_user_id(
    tmp_path,
    invalid_user_id,
):

    with pytest.raises(ValueError):

        MemoryDatabase(
            tmp_path / "memory.db",
            invalid_user_id,
        )