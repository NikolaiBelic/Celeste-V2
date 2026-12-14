import pytest

from celeste.storage.database import Database
from celeste.storage.conversations import ConversationRepository
from celeste.storage.embeddings import EmbeddingRepository
from celeste.embeddings.search import SemanticSearch


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()

    return db


@pytest.fixture
def indexed_database(database):
    conversations = ConversationRepository(database)
    embeddings = EmbeddingRepository(database)

    first = conversations.create()
    second = conversations.create()

    message_a = conversations.add_message(
        first, "user", "Mi perro se llama Kenya."
    )

    message_b = conversations.add_message(
        second, "user", "Mi perro pesa 16 kilos."
    )

    message_c = conversations.add_message(
        second, "user", "Trabajo como desarrollador."
    )

    embeddings.save(message_a, "bge-m3", [1.0, 0.0])
    embeddings.save(message_b, "bge-m3", [0.8, 0.2])
    embeddings.save(message_c, "bge-m3", [0.0, 1.0])

    return database


def test_search_orders_results_by_similarity(indexed_database):
    search = SemanticSearch(indexed_database)

    results = search.search(
        [1.0, 0.0],
        model="bge-m3",
    )

    assert len(results) == 3

    assert results[0]["content"] == "Mi perro se llama Kenya."
    assert results[1]["content"] == "Mi perro pesa 16 kilos."
    assert results[2]["content"] == "Trabajo como desarrollador."

    assert results[0]["score"] == pytest.approx(1.0)


def test_search_respects_limit(indexed_database):
    search = SemanticSearch(indexed_database)

    results = search.search(
        [1.0, 0.0],
        model="bge-m3",
        limit=2,
    )

    assert len(results) == 2


def test_search_filters_by_model(indexed_database):
    search = SemanticSearch(indexed_database)

    results = search.search(
        [1.0, 0.0],
        model="another-model",
    )

    assert results == []


def test_search_filters_by_dimensions(indexed_database):
    search = SemanticSearch(indexed_database)

    results = search.search(
        [1.0, 0.0, 0.0],
        model="bge-m3",
    )

    assert results == []


def test_search_across_conversations(indexed_database):
    search = SemanticSearch(indexed_database)

    results = search.search(
        [1.0, 0.0],
        model="bge-m3",
        limit=2,
    )

    assert (
        results[0]["conversation_id"]
        != results[1]["conversation_id"]
    )


def test_search_preserves_metadata(indexed_database):
    search = SemanticSearch(indexed_database)

    results = search.search(
        [1.0, 0.0],
        model="bge-m3",
        limit=1,
    )

    result = results[0]

    assert result["message_id"] == 1
    assert result["conversation_id"] == 1
    assert result["role"] == "user"
    assert result["created_at"]


def test_search_rejects_empty_vector(database):
    search = SemanticSearch(database)

    with pytest.raises(ValueError):
        search.search([], model="bge-m3")


def test_search_rejects_invalid_limit(database):
    search = SemanticSearch(database)

    with pytest.raises(ValueError):
        search.search(
            [1.0, 0.0],
            model="bge-m3",
            limit=0,
        )


from contextlib import closing

from celeste.storage.database import Database
from celeste.storage.embeddings import EmbeddingRepository
from celeste.embeddings.search import SemanticSearch


@pytest.fixture
def temporal_search(tmp_path):
    database = Database(tmp_path / "temporal.db")
    database.initialize()

    with closing(database.connect()) as connection:

        connection.execute(
            """
            INSERT INTO conversations (id, created_at)
            VALUES (1, '2026-05-01T10:00:00+00:00')
            """
        )

        connection.executemany(
            """
            INSERT INTO messages (
                id,
                conversation_id,
                role,
                content,
                created_at
            )
            VALUES (?, 1, 'user', ?, ?)
            """,
            [
                (
                    1,
                    "Estoy preparando las vacaciones.",
                    "2026-05-20T10:00:00+00:00",
                ),
                (
                    2,
                    "Estoy en Asturias.",
                    "2026-06-01T10:00:00+00:00",
                ),
                (
                    3,
                    "He visitado Covadonga.",
                    "2026-06-24T10:00:00+00:00",
                ),
                (
                    4,
                    "Ya estoy de vuelta.",
                    "2026-07-01T10:00:00+00:00",
                ),
                (
                    5,
                    "En junio estuve en Asturias.",
                    "2026-08-15T10:00:00+00:00",
                ),
            ],
        )

        connection.commit()

    repository = EmbeddingRepository(database)

    for message_id in range(1, 6):
        repository.save(
            message_id,
            "test-model",
            [1.0, 0.0],
        )

    return SemanticSearch(database)


def test_search_filters_date_range(temporal_search):
    results = temporal_search.search(
        [1.0, 0.0],
        model="test-model",
        date_from="2026-06-01",
        date_to="2026-07-01",
    )

    assert {
        result["message_id"]
        for result in results
    } == {2, 3}


def test_search_filters_start_date(temporal_search):
    results = temporal_search.search(
        [1.0, 0.0],
        model="test-model",
        date_from="2026-07-01",
    )

    assert {
        result["message_id"]
        for result in results
    } == {4, 5}


def test_search_filters_end_date(temporal_search):
    results = temporal_search.search(
        [1.0, 0.0],
        model="test-model",
        date_to="2026-06-01",
    )

    assert {
        result["message_id"]
        for result in results
    } == {1}


def test_global_search_preserves_later_reports(
    temporal_search,
):
    results = temporal_search.search(
        [1.0, 0.0],
        model="test-model",
        limit=10,
    )

    assert {
        result["message_id"]
        for result in results
    } == {1, 2, 3, 4, 5}
