import sqlite3

import pytest

from uuid import uuid4
from contextlib import closing

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.text_search import TextSearch


@pytest.fixture
def database(tmp_path):

    user_id = str(uuid4())

    database = MemoryDatabase(
        tmp_path / f"{user_id}.db",
        user_id,
    )

    database.create()

    return database


@pytest.fixture
def repository(database):
    return EpisodicRepository(database)


@pytest.fixture
def search(database):
    return TextSearch(database)


def test_fts_rebuild_preserves_all_messages(
    database,
    repository,
    search,
):

    first = repository.add_message(
        "user",
        "Kenya pesa 16 kilos.",
    )

    second = repository.add_message(
        "assistant",
        "Kenya es una perra.",
    )

    with closing(database.connect()) as connection:

        connection.execute("""
            INSERT INTO episodic_messages_fts (
                episodic_messages_fts
            )
            VALUES ('delete-all')
        """)

        connection.commit()

        assert search.search("Kenya") == []

        connection.execute("""
            INSERT INTO episodic_messages_fts (
                episodic_messages_fts
            )
            VALUES ('rebuild')
        """)

        connection.commit()

    results = search.search("Kenya")

    assert len(results) == 2

    assert {
        result["message_id"]
        for result in results
    } == {first, second}

    assert len(repository.get_messages()) == 2


def test_fts_rebuild_does_not_duplicate_results(
    database,
    repository,
    search,
):

    message_id = repository.add_message(
        "user",
        "Estuve de viaje en Asturias.",
    )

    with closing(database.connect()) as connection:

        for _ in range(3):

            connection.execute("""
                INSERT INTO episodic_messages_fts (
                    episodic_messages_fts
                )
                VALUES ('rebuild')
            """)

        connection.commit()

    results = search.search("Asturias")

    assert len(results) == 1
    assert results[0]["message_id"] == message_id


def test_fts_results_survive_database_reopening(
    database,
    repository,
):

    message_id = repository.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    reopened_database = MemoryDatabase(
        database.path,
        database.user_id,
    )

    reopened_database.validate()

    search = TextSearch(reopened_database)

    results = search.search("Kenya")

    assert len(results) == 1
    assert results[0]["message_id"] == message_id


@pytest.fixture(
    params=[
        (
            "episodic_messages",
            "episodic_messages_fts",
        ),
        (
            "semantic_observations",
            "semantic_observations_fts",
        ),
    ]
)
def indexed_table(request):

    return request.param


def insert_content(
    connection,
    table,
    content,
):

    timestamp = "2026-12-18T10:00:00+00:00"

    if table == "episodic_messages":

        return connection.execute("""
            INSERT INTO episodic_messages (
                role,
                content,
                created_at
            )
            VALUES ('user', ?, ?)
        """, (
            content,
            timestamp,
        )).lastrowid

    return connection.execute("""
        INSERT INTO semantic_observations (
            content,
            created_at
        )
        VALUES (?, ?)
    """, (
        content,
        timestamp,
    )).lastrowid


def check_fts_integrity(connection, index):

    connection.execute(f"""
        INSERT INTO {index} (
            {index},
            rank
        )
        VALUES ('integrity-check', 1)
    """)


def test_fts_detects_and_recovers_index_drift(
    database,
    indexed_table,
):

    table, index = indexed_table

    with closing(database.connect()) as connection:

        insert_content(
            connection,
            table,
            "Kenya pesa 16 kilos.",
        )

        connection.commit()

        check_fts_integrity(connection, index)

        connection.execute(f"""
            INSERT INTO {index} ({index})
            VALUES ('delete-all')
        """)

        connection.commit()

        with pytest.raises(sqlite3.DatabaseError):

            check_fts_integrity(
                connection,
                index,
            )

        connection.rollback()

        connection.execute(f"""
            INSERT INTO {index} ({index})
            VALUES ('rebuild')
        """)

        connection.commit()

        check_fts_integrity(connection, index)

        results = connection.execute(f"""
            SELECT rowid
            FROM {index}
            WHERE {index} MATCH ?
        """, ("Kenya",)).fetchall()

        assert len(results) == 1


def test_fts_integrity_after_insert_update_delete(
    database,
    indexed_table,
):

    table, index = indexed_table

    with closing(database.connect()) as connection:

        message_id = insert_content(
            connection,
            table,
            "Kenya pesa 16 kilos.",
        )

        connection.commit()

        check_fts_integrity(connection, index)

        connection.execute(f"""
            UPDATE {table}
            SET content = ?
            WHERE id = ?
        """, (
            "Kenya pesa 15 kilos.",
            message_id,
        ))

        connection.commit()

        check_fts_integrity(connection, index)

        assert connection.execute(f"""
            SELECT rowid
            FROM {index}
            WHERE {index} MATCH ?
        """, ("16",)).fetchall() == []

        results = connection.execute(f"""
            SELECT rowid
            FROM {index}
            WHERE {index} MATCH ?
        """, ("15",)).fetchall()

        assert len(results) == 1

        connection.execute(f"""
            DELETE FROM {table}
            WHERE id = ?
        """, (message_id,))

        connection.commit()

        check_fts_integrity(connection, index)

        assert connection.execute(f"""
            SELECT rowid
            FROM {index}
            WHERE {index} MATCH ?
        """, ("Kenya",)).fetchall() == []