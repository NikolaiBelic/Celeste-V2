
from contextlib import closing

import pytest

from celeste.storage.database import Database
from celeste.users import UserRepository
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.text_search import TextSearch


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()
    return db


@pytest.fixture
def repository(database):
    return EpisodicRepository(database)


@pytest.fixture
def search(database):
    return TextSearch(database)


@pytest.fixture
def users(database):
    repository = UserRepository(database)

    return (
        repository.create("Nico", is_admin=True),
        repository.create("Pablo"),
    )


def test_fts_rebuild_preserves_all_messages(
    database,
    repository,
    search,
    users,
):
    nico, pablo = users

    first = repository.add_message(
        nico.id,
        "user",
        "Kenya pesa 16 kilos.",
    )

    second = repository.add_message(
        pablo.id,
        "user",
        "Kenya es una perra.",
    )

    with closing(database.connect()) as connection:

        connection.execute("""
            INSERT INTO episodic_messages_fts(
                episodic_messages_fts
            )
            VALUES ('delete-all')
        """)

        connection.commit()

        assert search.search(nico.id, "Kenya") == []
        assert search.search(pablo.id, "Kenya") == []

        connection.execute("""
            INSERT INTO episodic_messages_fts(
                episodic_messages_fts
            )
            VALUES ('rebuild')
        """)

        connection.commit()

    assert [
        result["message_id"]
        for result in search.search(nico.id, "Kenya")
    ] == [first]

    assert [
        result["message_id"]
        for result in search.search(pablo.id, "Kenya")
    ] == [second]


def test_fts_rebuild_does_not_duplicate_results(
    database,
    repository,
    search,
    users,
):
    nico, _ = users

    message_id = repository.add_message(
        nico.id,
        "user",
        "Estuve de viaje en Asturias.",
    )

    with closing(database.connect()) as connection:

        for _ in range(3):
            connection.execute("""
                INSERT INTO episodic_messages_fts(
                    episodic_messages_fts
                )
                VALUES ('rebuild')
            """)

        connection.commit()

    results = search.search(nico.id, "Asturias")

    assert len(results) == 1
    assert results[0]["message_id"] == message_id


def test_fts_results_survive_database_reopening(
    database,
    repository,
    users,
):
    nico, _ = users

    message_id = repository.add_message(
        nico.id,
        "user",
        "Mi perra se llama Kenya.",
    )

    reopened_database = Database(database.path)
    reopened_database.initialize()

    search = TextSearch(reopened_database)

    results = search.search(nico.id, "Kenya")

    assert len(results) == 1
    assert results[0]["message_id"] == message_id
