import pytest
import struct

from celeste.embeddings.similarity import (
    cosine_similarity,
    cosine_similarity_batch,
)

from random import Random
from uuid import uuid4
from contextlib import closing
from unittest.mock import patch

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository
from celeste.memory.episodic.vector_search import VectorSearch


@pytest.fixture
def databases(tmp_path):

    nico_id = str(uuid4())
    pablo_id = str(uuid4())

    nico = MemoryDatabase(
        tmp_path / f"{nico_id}.db",
        nico_id,
    )

    pablo = MemoryDatabase(
        tmp_path / f"{pablo_id}.db",
        pablo_id,
    )

    nico.create()
    pablo.create()

    return nico, pablo


@pytest.fixture
def database(databases):
    return databases[0]


@pytest.fixture
def search(database):
    return VectorSearch(database)


@pytest.fixture
def dataset(databases):

    nico, pablo = databases

    nico_messages = EpisodicRepository(nico)
    pablo_messages = EpisodicRepository(pablo)

    nico_embeddings = EmbeddingRepository(nico)
    pablo_embeddings = EmbeddingRepository(pablo)

    m1 = nico_messages.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    m2 = pablo_messages.add_message(
        "user",
        "Mi perro se llama Coco.",
    )

    m3 = nico_messages.add_message(
        "user",
        "Trabajo como desarrollador.",
    )

    nico_embeddings.save(
        m1,
        "bge-m3",
        [0.8, 0.6],
    )

    pablo_embeddings.save(
        m2,
        "bge-m3",
        [1.0, 0.0],
    )

    nico_embeddings.save(
        m3,
        "bge-m3",
        [0.0, 1.0],
    )

    return nico, pablo, m1, m2, m3


def test_search_returns_ranked_results(
    search,
    dataset,
):

    _, _, m1, _, m3 = dataset

    results = search.search(
        [1.0, 0.0],
        "bge-m3",
    )

    assert [
        result["message_id"]
        for result in results
    ] == [m1, m3]

    assert results[0]["score"] == pytest.approx(0.8)

    assert results[1]["score"] == pytest.approx(0.0)


def test_search_isolates_users(dataset):

    nico, pablo, m1, m2, m3 = dataset

    assert m1 == m2

    nico_results = VectorSearch(nico).search(
        [1.0, 0.0],
        "bge-m3",
    )

    pablo_results = VectorSearch(pablo).search(
        [1.0, 0.0],
        "bge-m3",
    )

    assert [
        r["message_id"]
        for r in nico_results
    ] == [m1, m3]

    assert [
        r["message_id"]
        for r in pablo_results
    ] == [m2]

    assert all(
        r["users_id"] == nico.user_id
        for r in nico_results
    )

    assert all(
        r["users_id"] == pablo.user_id
        for r in pablo_results
    )

    assert nico_results[0]["content"] == (
        "Mi perra se llama Kenya."
    )

    assert pablo_results[0]["content"] == (
        "Mi perro se llama Coco."
    )

def test_foreign_vectors_are_not_scored(
    search,
    dataset,
):

    with patch(
        "celeste.memory.retrieval.vector_search.cosine_similarity_batch",
        wraps=cosine_similarity_batch,
    ) as similarity:

        search.search(
            [1.0, 0.0],
            "bge-m3",
        )

    scored_vectors = sum(
        call.args[1].shape[0]
        for call in similarity.call_args_list
    )

    assert scored_vectors == 2

def test_search_respects_limit(
    search,
    dataset,
):

    _, _, m1, _, _ = dataset

    results = search.search(
        [1.0, 0.0],
        "bge-m3",
        limit=1,
    )

    assert len(results) == 1

    assert results[0]["message_id"] == m1


def test_search_filters_by_model(
    search,
    dataset,
):

    assert search.search(
        [1.0, 0.0],
        "unknown-model",
    ) == []


def test_search_filters_by_dimensions(
    search,
    dataset,
):

    assert search.search(
        [1.0, 0.0, 0.0],
        "bge-m3",
    ) == []


def test_wrong_owner_cannot_search_memory(dataset):

    nico, _, _, _, _ = dataset

    wrong_database = MemoryDatabase(
        nico.path,
        str(uuid4()),
    )

    search = VectorSearch(wrong_database)

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):

        search.search(
            [1.0, 0.0],
            "bge-m3",
        )


def test_search_empty_database(search):

    assert search.search(
        [1.0, 0.0],
        "bge-m3",
    ) == []


def test_search_rejects_empty_vector(
    search,
    dataset,
):

    with pytest.raises(
        ValueError,
        match="Query embedding cannot be empty",
    ):

        search.search(
            [],
            "bge-m3",
        )


@pytest.mark.parametrize("limit", [0, -1])
def test_search_rejects_invalid_limit(
    search,
    dataset,
    limit,
):

    with pytest.raises(
        ValueError,
        match="Search limit must be positive",
    ):

        search.search(
            [1.0, 0.0],
            "bge-m3",
            limit=limit,
        )


def test_search_respects_temporal_range(
    search,
    dataset,
):

    nico, pablo, m1, m2, m3 = dataset

    with closing(nico.connect()) as connection:

        connection.executemany("""
            UPDATE episodic_messages
            SET created_at = ?
            WHERE id = ?
        """, [
            ("2026-06-01T00:00:00+00:00", m1),
            ("2026-07-01T00:00:00+00:00", m3),
        ])

        connection.commit()

    with closing(pablo.connect()) as connection:

        connection.execute("""
            UPDATE episodic_messages
            SET created_at = ?
            WHERE id = ?
        """, (
            "2026-06-15T12:00:00+00:00",
            m2,
        ))

        connection.commit()

    results = search.search(
        [1.0, 0.0],
        "bge-m3",
        date_from="2026-06-01T00:00:00+00:00",
        date_to="2026-07-01T00:00:00+00:00",
    )

    assert [
        result["message_id"]
        for result in results
    ] == [m1]


def test_search_preserves_message_metadata(
    search,
    dataset,
):

    nico, _, m1, _, _ = dataset

    results = search.search(
        [1.0, 0.0],
        "bge-m3",
        limit=1,
    )

    result = results[0]

    assert result["message_id"] == m1
    assert result["users_id"] == nico.user_id
    assert result["role"] == "user"

    assert result["content"] == (
        "Mi perra se llama Kenya."
    )

    assert result["created_at"]
    assert "score" in result
    assert "conversation_id" not in result


def test_search_breaks_score_ties_by_message_id(
    database,
    search,
):

    messages = EpisodicRepository(database)
    embeddings = EmbeddingRepository(database)

    first = messages.add_message(
        "user",
        "Primer mensaje.",
    )

    second = messages.add_message(
        "user",
        "Segundo mensaje.",
    )

    embeddings.save(
        second,
        "bge-m3",
        [1.0, 0.0],
    )

    embeddings.save(
        first,
        "bge-m3",
        [1.0, 0.0],
    )

    results = search.search(
        [1.0, 0.0],
        "bge-m3",
    )

    assert [
        result["message_id"]
        for result in results
    ] == [first, second]


def test_vector_results_are_independent_of_foreign_memory(
    search,
    dataset,
):

    _, pablo, _, _, _ = dataset

    before = search.search(
        [1.0, 0.0],
        "bge-m3",
    )

    messages = EpisodicRepository(pablo)
    embeddings = EmbeddingRepository(pablo)

    for i in range(100):

        message_id = messages.add_message(
            "user",
            f"Mensaje de Pablo {i}",
        )

        embeddings.save(
            message_id,
            "bge-m3",
            [1.0, 0.0],
        )

    after = search.search(
        [1.0, 0.0],
        "bge-m3",
    )

    assert before == after

@pytest.mark.parametrize(
    "batch_size",
    [1, 3, 512],
)
def test_batch_search_matches_scalar_search(
    database,
    search,
    monkeypatch,
    batch_size,
):

    monkeypatch.setattr(
        "celeste.memory.retrieval.vector_search.BATCH_SIZE",
        batch_size,
    )

    random = Random(42)

    dimensions = 1024

    messages = EpisodicRepository(database)
    embeddings = EmbeddingRepository(database)

    query = [
        random.uniform(-1, 1)
        for _ in range(dimensions)
    ]

    expected = []

    for i in range(17):

        vector = [
            random.uniform(-1, 1)
            for _ in range(dimensions)
        ]

        message_id = messages.add_message(
            "user",
            f"Mensaje {i}",
        )

        embeddings.save(
            message_id,
            "bge-m3",
            vector,
        )

        stored_vector = struct.unpack(
            f"<{dimensions}f",
            struct.pack(
                f"<{dimensions}f",
                *vector,
            ),
        )

        expected.append((
            message_id,
            cosine_similarity(
                query,
                stored_vector,
            ),
        ))

    expected.sort(
        key=lambda item: (
            -item[1],
            item[0],
        )
    )

    results = search.search(
        query,
        "bge-m3",
        limit=7,
    )

    expected = expected[:7]

    assert [
        result["message_id"]
        for result in results
    ] == [
        item[0]
        for item in expected
    ]

    assert [
        result["score"]
        for result in results
    ] == pytest.approx(
        [item[1] for item in expected],
        abs=1e-12,
        rel=1e-12,
    )


def test_search_rejects_zero_query(
    search,
):

    with pytest.raises(
        ValueError,
        match="Embedding norm cannot be zero",
    ):

        search.search(
            [0.0, 0.0],
            "bge-m3",
        )


def test_search_rejects_zero_stored_vector(
    database,
    search,
):

    messages = EpisodicRepository(database)
    embeddings = EmbeddingRepository(database)

    message_id = messages.add_message(
        "user",
        "Invalid embedding",
    )

    embeddings.save(
        message_id,
        "bge-m3",
        [0.0, 0.0],
    )

    with pytest.raises(
        ValueError,
        match="Embedding norm cannot be zero",
    ):

        search.search(
            [1.0, 0.0],
            "bge-m3",
        )


def test_score_ties_across_batches(
    database,
    search,
    monkeypatch,
):

    monkeypatch.setattr(
        "celeste.memory.retrieval.vector_search.BATCH_SIZE",
        2,
    )

    messages = EpisodicRepository(database)
    embeddings = EmbeddingRepository(database)

    ids = []

    for i in range(7):

        message_id = messages.add_message(
            "user",
            f"Mensaje {i}",
        )

        embeddings.save(
            message_id,
            "bge-m3",
            [1.0, 0.0],
        )

        ids.append(message_id)

    results = search.search(
        [1.0, 0.0],
        "bge-m3",
        limit=3,
    )

    assert [
        result["message_id"]
        for result in results
    ] == ids[:3]
