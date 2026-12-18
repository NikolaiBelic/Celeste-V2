import sqlite3

import pytest

from contextlib import closing

from celeste.storage.sqlite import SQLiteDatabase


class SampleDatabase(SQLiteDatabase):

    application_id = 123456
    schema_version = 1

    required_tables = frozenset({
        "sample",
    })

    schema_sql = """
        CREATE TABLE sample (
            id INTEGER PRIMARY KEY,
            content TEXT NOT NULL
        );
    """

    def create(self) -> None:
        self._create_schema()


def test_create_database(tmp_path):

    database = SampleDatabase(
        tmp_path / "sample.db"
    )

    database.create()

    assert database.path.is_file()

    database.validate()


def test_create_parent_directories(tmp_path):

    database = SampleDatabase(
        tmp_path / "nested" / "data" / "sample.db"
    )

    database.create()

    assert database.path.is_file()


def test_application_id(tmp_path):

    database = SampleDatabase(
        tmp_path / "sample.db"
    )

    database.create()

    with closing(database.connect()) as connection:

        application_id = connection.execute(
            "PRAGMA application_id"
        ).fetchone()[0]

    assert application_id == database.application_id


def test_schema_version(tmp_path):

    database = SampleDatabase(
        tmp_path / "sample.db"
    )

    database.create()

    with closing(database.connect()) as connection:

        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

    assert version == database.schema_version


def test_foreign_keys_enabled(tmp_path):

    database = SampleDatabase(
        tmp_path / "sample.db"
    )

    database.create()

    with closing(database.connect()) as connection:

        enabled = connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0]

    assert enabled == 1


def test_missing_database_is_not_created(tmp_path):

    database = SampleDatabase(
        tmp_path / "missing.db"
    )

    with pytest.raises(sqlite3.OperationalError):
        database.connect()

    assert not database.path.exists()


def test_existing_database_is_not_overwritten(tmp_path):

    database = SampleDatabase(
        tmp_path / "sample.db"
    )

    database.create()

    with closing(database.connect()) as connection:

        connection.execute(
            "INSERT INTO sample (content) VALUES (?)",
            ("Original content",),
        )

        connection.commit()

    with pytest.raises(FileExistsError):
        database.create()

    with closing(database.connect()) as connection:

        content = connection.execute(
            "SELECT content FROM sample"
        ).fetchone()[0]

    assert content == "Original content"


def test_invalid_application_id(tmp_path):

    database = SampleDatabase(
        tmp_path / "sample.db"
    )

    database.create()

    with closing(sqlite3.connect(database.path)) as connection:

        connection.execute(
            "PRAGMA application_id = 999"
        )

        connection.commit()

    with pytest.raises(
        RuntimeError,
        match="Invalid database application ID",
    ):
        database.connect()


def test_invalid_schema_version(tmp_path):

    database = SampleDatabase(
        tmp_path / "sample.db"
    )

    database.create()

    with closing(sqlite3.connect(database.path)) as connection:

        connection.execute(
            "PRAGMA user_version = 999"
        )

        connection.commit()

    with pytest.raises(
        RuntimeError,
        match="Unsupported database schema version",
    ):
        database.connect()


def test_missing_required_table(tmp_path):

    database = SampleDatabase(
        tmp_path / "sample.db"
    )

    database.create()

    with closing(sqlite3.connect(database.path)) as connection:

        connection.execute(
            "DROP TABLE sample"
        )

        connection.commit()

    with pytest.raises(
        RuntimeError,
        match="Missing tables: sample",
    ):
        database.connect()


def test_schema_creation_is_atomic(tmp_path):

    class InvalidDatabase(SampleDatabase):

        schema_sql = """
            CREATE TABLE sample (
                id INTEGER PRIMARY KEY
            );

            INVALID SQL;
        """

    database = InvalidDatabase(
        tmp_path / "invalid.db"
    )

    with pytest.raises(sqlite3.OperationalError):
        database.create()

    with closing(sqlite3.connect(database.path)) as connection:

        tables = connection.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
        """).fetchall()

        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        application_id = connection.execute(
            "PRAGMA application_id"
        ).fetchone()[0]

    assert tables == []
    assert version == 0
    assert application_id == 0

@pytest.mark.parametrize(
    "database_type",
    ["central", "memory"],
)
def test_database_connection_policy(
    tmp_path,
    database_type,
):

    from contextlib import closing
    from uuid import uuid4

    from celeste.storage.central import CentralDatabase
    from celeste.memory.database import MemoryDatabase

    if database_type == "central":

        database = CentralDatabase(
            tmp_path / "central.db"
        )

        database.initialize()

    else:

        database = MemoryDatabase(
            tmp_path / "memory.db",
            str(uuid4()),
        )

        database.create()

    for _ in range(2):

        with closing(database.connect()) as connection:

            assert connection.execute(
                "PRAGMA foreign_keys"
            ).fetchone()[0] == 1

            assert connection.execute(
                "PRAGMA busy_timeout"
            ).fetchone()[0] == 5000

            assert connection.execute(
                "PRAGMA synchronous"
            ).fetchone()[0] == 2

            assert connection.execute(
                "PRAGMA journal_mode"
            ).fetchone()[0] == "delete"