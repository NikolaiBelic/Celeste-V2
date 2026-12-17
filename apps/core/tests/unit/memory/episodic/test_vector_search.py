
from contextlib import closing
from unittest.mock import patch

import pytest

from celeste.storage.database import Database
from celeste.users import UserRepository
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository
from celeste.memory.episodic.vector_search import VectorSearch


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "vector_test.db")
    db.initialize()
    return db


@pytest.fixture
def dataset(database):

    users = UserRepository(database)
    messages = EpisodicRepository(database)
    embeddings = EmbeddingRepository(database)

    nico = users.create("Nico", is_admin=True)
    pablo = users.create("Pablo")

    m1 = messages.add_message(
        nico.id, "user", "Mi perra se llama Kenya."
    )

    m2 = messages.add_message(
        pablo.id, "user", "Mi perro se llama Coco."
    )

    m3 = messages.add_message(
        nico.id, "user", "Trabajo como desarrollador."
    )

    embeddings.save(
        nico.id, m1, "bge-m3", [0.8, 0.6]
    )

    embeddings.save(
        pablo.id, m2, "bge-m3", [1.0, 0.0]
    )

    embeddings.save(
        nico.id, m3, "bge-m3", [0.0, 1.0]
    )

    return nico, pablo, m1, m2, m3


@pytest.fixture
def search(database):
    return VectorSearch(database)


def test_search_returns_ranked_results(search, dataset):
    nico, _, m1, _, m3 = dataset

    results = search.search(
        nico.id,
        [1.0, 0.0],
        "bge-m3",
    )

    assert [
        result["message_id"]
        for result in results
    ] == [m1, m3]

    assert results[0]["score"] == pytest.approx(0.8)
    assert results[1]["score"] == pytest.approx(0.0)


def test_search_isolates_users(search, dataset):
    nico, pablo, m1, m2, m3 = dataset

    nico_results = search.search(
        nico.id, [1.0, 0.0], "bge-m3"
    )

    pablo_results = search.search(
        pablo.id, [1.0, 0.0], "bge-m3"
    )

    assert [
        r["message_id"] for r in nico_results
    ] == [m1, m3]

    assert [
        r["message_id"] for r in pablo_results
    ] == [m2]

    assert all(
        r["users_id"] == nico.id
        for r in nico_results
    )

    assert all(
        r["users_id"] == pablo.id
        for r in pablo_results
    )


def test_foreign_vectors_are_not_scored(search, dataset):
    nico, _, _, _, _ = dataset

    with patch(
        "celeste.memory.episodic.vector_search.cosine_similarity",
        return_value=0.5,
    ) as similarity:

        search.search(
            nico.id, [1.0, 0.0], "bge-m3"
        )

    assert similarity.call_count == 2


def test_search_respects_limit(search, dataset):
    nico, _, m1, _, _ = dataset

    results = search.search(
        nico.id,
        [1.0, 0.0],
        "bge-m3",
        limit=1,
    )

    assert len(results) == 1
    assert results[0]["message_id"] == m1


def test_search_filters_by_model(search, dataset):
    nico, _, _, _, _ = dataset

    assert search.search(
        nico.id,
        [1.0, 0.0],
        "unknown-model",
    ) == []


def test_search_filters_by_dimensions(search, dataset):
    nico, _, _, _, _ = dataset

    assert search.search(
        nico.id,
        [1.0, 0.0, 0.0],
        "bge-m3",
    ) == []


def test_search_unknown_user(search, dataset):
    assert search.search(
        999,
        [1.0, 0.0],
        "bge-m3",
    ) == []


def test_search_empty_database(search):
    assert search.search(
        1,
        [1.0, 0.0],
        "bge-m3",
    ) == []


def test_search_rejects_empty_vector(search, dataset):
    nico, _, _, _, _ = dataset

    with pytest.raises(
        ValueError,
        match="Query embedding cannot be empty",
    ):
        search.search(
            nico.id, [], "bge-m3"
        )


@pytest.mark.parametrize("limit", [0, -1])
def test_search_rejects_invalid_limit(
    search,
    dataset,
    limit,
):
    nico, _, _, _, _ = dataset

    with pytest.raises(
        ValueError,
        match="Search limit must be positive",
    ):
        search.search(
            nico.id,
            [1.0, 0.0],
            "bge-m3",
            limit=limit,
        )


def test_search_respects_temporal_range(
    database,
    search,
    dataset,
):
    nico, _, m1, m2, m3 = dataset

    with closing(database.connect()) as connection:

        connection.executemany(
            """
            UPDATE episodic_messages
            SET created_at = ?
            WHERE id = ?
            """,
            [
                ("2026-06-01T00:00:00+00:00", m1),
                ("2026-06-15T12:00:00+00:00", m2),
                ("2026-07-01T00:00:00+00:00", m3),
            ],
        )

        connection.commit()

    results = search.search(
        nico.id,
        [1.0, 0.0],
        "bge-m3",
        date_from="2026-06-01T00:00:00+00:00",
        date_to="2026-07-01T00:00:00+00:00",
    )

    assert [
        result["message_id"]
        for result in results
    ] == [m1]


def test_search_preserves_message_metadata(search, dataset):
    nico, _, m1, _, _ = dataset

    results = search.search(
        nico.id,
        [1.0, 0.0],
        "bge-m3",
        limit=1,
    )

    result = results[0]

    assert result["message_id"] == m1
    assert result["users_id"] == nico.id
    assert result["role"] == "user"
    assert result["content"] == "Mi perra se llama Kenya."
    assert result["created_at"]
    assert "score" in result
    assert "conversation_id" not in result
