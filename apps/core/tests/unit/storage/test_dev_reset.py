import runpy
import sqlite3

from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest

from celeste.config.settings import Settings
from celeste.storage.central import CentralDatabase
from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository


SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "reset_dev_database.py"
)

reset_development = runpy.run_path(
    str(SCRIPT)
)["reset_development"]


@pytest.fixture
def settings(tmp_path):

    return Settings(
        environment="dev",
        data_dir=tmp_path / "dev",
    )


def test_reset_initializes_empty_central_database(settings):

    archive = reset_development(settings)

    assert archive is None

    database = CentralDatabase(
        settings.database_path
    )

    database.validate()

    with closing(database.connect()) as connection:

        assert connection.execute(
            "SELECT COUNT(*) FROM users"
        ).fetchone()[0] == 0


def test_reset_archives_previous_databases(settings):

    settings.data_dir.mkdir(parents=True)

    # Simular la antigua base de datos monolítica.
    with closing(
        sqlite3.connect(settings.database_path)
    ) as connection:

        connection.execute(
            "CREATE TABLE old_messages (content TEXT)"
        )

        connection.execute(
            "INSERT INTO old_messages VALUES ('Old memory')"
        )

        connection.commit()

    user_id = str(uuid4())

    memory_database = MemoryDatabase(
        settings.memory_dir / f"{user_id}.db",
        user_id,
    )

    memory_database.create()

    repository = EpisodicRepository(memory_database)

    repository.add_message(
        "user",
        "Kenya pesa 16 kilos.",
    )

    archive = reset_development(settings)

    assert archive is not None

    archived_central = (
        archive / "celeste_test.db"
    )

    archived_memory = (
        archive / "memories" / f"{user_id}.db"
    )

    assert archived_central.is_file()
    assert archived_memory.is_file()
    assert not settings.memory_dir.exists()

    with closing(
        sqlite3.connect(archived_central)
    ) as connection:

        assert connection.execute(
            "SELECT content FROM old_messages"
        ).fetchone()[0] == "Old memory"

    recovered_database = MemoryDatabase(
        archived_memory,
        user_id,
    )

    recovered_repository = EpisodicRepository(
        recovered_database
    )

    assert (
        recovered_repository.get_messages()[0]["content"]
        == "Kenya pesa 16 kilos."
    )

    CentralDatabase(
        settings.database_path
    ).validate()


def test_reset_rejects_production(tmp_path):

    settings = Settings(
        environment="prod",
        data_dir=tmp_path / "prod",
    )

    with pytest.raises(
        RuntimeError,
        match="only allowed in DEV",
    ):
        reset_development(settings)

    assert not settings.data_dir.exists()


@pytest.mark.parametrize(
    "suffix",
    ["-wal", "-shm", "-journal"],
)
def test_reset_rejects_pending_central_journal(
    settings,
    suffix,
):

    settings.data_dir.mkdir(parents=True)

    journal = Path(
        f"{settings.database_path}{suffix}"
    )

    journal.touch()

    with pytest.raises(
        RuntimeError,
        match="Pending database journal",
    ):
        reset_development(settings)

    assert journal.exists()


def test_reset_rejects_pending_memory_journal(settings):

    settings.memory_dir.mkdir(parents=True)

    journal = settings.memory_dir / "user.db-wal"

    journal.touch()

    with pytest.raises(
        RuntimeError,
        match="Pending memory journal",
    ):
        reset_development(settings)

    assert journal.exists()


def test_reset_rolls_back_if_installation_fails(
    settings,
    monkeypatch,
):

    settings.memory_dir.mkdir(parents=True)

    old_database = settings.database_path
    old_database.write_bytes(b"old central")

    old_memory = settings.memory_dir / "old.db"
    old_memory.write_bytes(b"old memory")

    original_rename = Path.rename

    def failing_rename(self, target):

        if self.name == "new_database.db":

            raise OSError(
                "Simulated installation failure"
            )

        return original_rename(self, target)

    monkeypatch.setattr(
        Path,
        "rename",
        failing_rename,
    )

    with pytest.raises(
        OSError,
        match="Simulated installation failure",
    ):
        reset_development(settings)

    assert old_database.read_bytes() == b"old central"

    assert old_memory.read_bytes() == b"old memory"