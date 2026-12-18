import sqlite3

from contextlib import closing
from uuid import uuid4

import pytest

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.semantic.repository import SemanticRepository
from celeste.storage.schema import memory


TIMESTAMP = "2026-12-18T10:00:00+00:00"


@pytest.fixture
def legacy_database(tmp_path):

    database = MemoryDatabase(
        tmp_path / "legacy.db",
        str(uuid4()),
    )

    with closing(
        sqlite3.connect(database.path)
    ) as connection:

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.executescript(
            memory.SCHEMA_SQL_V1
        )

        connection.execute(
            f"PRAGMA application_id = {memory.APPLICATION_ID}"
        )

        connection.execute(
            "PRAGMA user_version = 1"
        )

        connection.execute(
            """
            INSERT INTO memory_metadata (
                id,
                users_id,
                created_at
            )
            VALUES (1, ?, ?)
            """,
            (
                database.user_id,
                TIMESTAMP,
            ),
        )

        connection.execute(
            """
            INSERT INTO episodic_messages (
                id,
                role,
                content,
                created_at
            )
            VALUES (1, 'user', ?, ?)
            """,
            (
                "Mi perra se llama Kenya.",
                TIMESTAMP,
            ),
        )

        connection.execute(
            """
            INSERT INTO semantic_observations (
                id,
                content,
                created_at
            )
            VALUES (1, ?, ?)
            """,
            (
                "La perra del usuario se llama Kenya.",
                TIMESTAMP,
            ),
        )

        connection.execute(
            """
            INSERT INTO semantic_evidence (
                semantic_observations_id,
                episodic_messages_id
            )
            VALUES (1, 1)
            """
        )

        connection.commit()

    return database


def test_new_database_uses_latest_schema(tmp_path):

    database = MemoryDatabase(
        tmp_path / "new.db",
        str(uuid4()),
    )

    database.create()

    with closing(database.connect()) as connection:

        assert connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0] == 2

        tables = database._get_tables(connection)

    assert "semantic_learning_results" in tables


def test_migrates_version_one_to_two(
    legacy_database,
):

    assert legacy_database.migrate() is True

    with closing(
        legacy_database.connect()
    ) as connection:

        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        tables = legacy_database._get_tables(
            connection
        )

    assert version == 2

    assert "semantic_learning_results" in tables


def test_migration_preserves_existing_memories(
    legacy_database,
):

    legacy_database.migrate()

    episodic = EpisodicRepository(
        legacy_database
    )

    semantic = SemanticRepository(
        legacy_database
    )

    assert episodic.get_message(1)["content"] == (
        "Mi perra se llama Kenya."
    )

    assert semantic.get_observation(1)["content"] == (
        "La perra del usuario se llama Kenya."
    )

    with closing(
        legacy_database.connect()
    ) as connection:

        evidence = connection.execute("""
            SELECT *
            FROM semantic_evidence
        """).fetchall()

        fts = connection.execute(
            """
            SELECT content
            FROM semantic_observations_fts
            WHERE semantic_observations_fts MATCH ?
            """,
            ("Kenya",),
        ).fetchall()

    assert len(evidence) == 1
    assert len(fts) == 1


def test_migration_is_idempotent(
    legacy_database,
):

    assert legacy_database.migrate() is True

    assert legacy_database.migrate() is False

    legacy_database.validate()


def test_migration_rejects_wrong_owner(
    legacy_database,
):

    wrong_database = MemoryDatabase(
        legacy_database.path,
        str(uuid4()),
    )

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):

        wrong_database.migrate()

    with closing(
        sqlite3.connect(legacy_database.path)
    ) as connection:

        assert connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0] == 1


def test_migration_rejects_unknown_version(
    legacy_database,
):

    with closing(
        sqlite3.connect(legacy_database.path)
    ) as connection:

        connection.execute(
            "PRAGMA user_version = 999"
        )

        connection.commit()

    with pytest.raises(
        RuntimeError,
        match="Unsupported database schema version",
    ):

        legacy_database.migrate()


def test_failed_migration_rolls_back(
    legacy_database,
    monkeypatch,
):

    monkeypatch.setattr(
        memory,
        "MIGRATION_1_TO_2_SQL",
        "CREATE TABLE migration_probe (id INTEGER);",
    )

    with pytest.raises(
        RuntimeError,
        match="Incompatible database schema",
    ):

        legacy_database.migrate()

    with closing(
        sqlite3.connect(legacy_database.path)
    ) as connection:

        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        tables = {
            row[0]
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                """
            )
        }

        observations = connection.execute(
            "SELECT COUNT(*) FROM semantic_observations"
        ).fetchone()[0]

    assert version == 1

    assert "migration_probe" not in tables

    assert observations == 1


def test_migration_does_not_create_missing_database(
    tmp_path,
):

    database = MemoryDatabase(
        tmp_path / "missing.db",
        str(uuid4()),
    )

    with pytest.raises(sqlite3.OperationalError):

        database.migrate()

    assert not database.path.exists()

def test_memory_manager_migrates_existing_memory(
    tmp_path,
):

    from celeste.storage.central import CentralDatabase
    from celeste.memory.manager import (
        MemoryManager,
        MemoryStoreStatus,
    )
    from celeste.users import UserRepository, UserService

    central = CentralDatabase(
        tmp_path / "central.db"
    )

    central.initialize()

    manager = MemoryManager(
        central,
        tmp_path / "memories",
    )

    users = UserRepository(central)

    service = UserService(
        users,
        manager,
    )

    user = service.register_initial_admin("Nico")

    database = manager.for_user(user.id)

    repository = EpisodicRepository(database)

    message_id = repository.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    # Reproduce un esquema V1 en esta base temporal.

    with closing(database.connect()) as connection:

        connection.execute(
            "DROP TABLE semantic_learning_results"
        )

        connection.execute(
            "PRAGMA user_version = 1"
        )

        connection.commit()

    migrated = manager.for_user(user.id)

    with closing(migrated.connect()) as connection:

        assert connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0] == 2

    assert EpisodicRepository(
        migrated
    ).get_message(
        message_id
    )["content"] == (
        "Mi perra se llama Kenya."
    )

    assert manager.get_status(
        user.id
    ) == MemoryStoreStatus.READY


def test_provision_resumes_legacy_memory(
    tmp_path,
):

    from celeste.storage.central import CentralDatabase
    from celeste.memory.manager import (
        MemoryManager,
        MemoryStoreStatus,
    )
    from celeste.users import UserRepository

    central = CentralDatabase(
        tmp_path / "central.db"
    )

    central.initialize()

    manager = MemoryManager(
        central,
        tmp_path / "memories",
    )

    users = UserRepository(central)

    user = users.create("Nico")

    database = MemoryDatabase(
        manager.memory_dir / f"{user.id}.db",
        user.id,
    )

    database.create()

    with closing(database.connect()) as connection:

        connection.execute(
            "DROP TABLE semantic_learning_results"
        )

        connection.execute(
            "PRAGMA user_version = 1"
        )

        connection.commit()

    assert manager.get_status(
        user.id
    ) == MemoryStoreStatus.PROVISIONING

    migrated = manager.provision(user.id)

    assert migrated.migrate() is False

    assert manager.get_status(
        user.id
    ) == MemoryStoreStatus.READY


def test_concurrent_migration(
    legacy_database,
):

    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2, timeout=10)

    def migrate():

        database = MemoryDatabase(
            legacy_database.path,
            legacy_database.user_id,
        )

        barrier.wait()

        return database.migrate()

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:

        futures = [
            executor.submit(migrate)
            for _ in range(2)
        ]

        results = [
            future.result()
            for future in futures
        ]

    assert sorted(results) == [False, True]

    legacy_database.validate()