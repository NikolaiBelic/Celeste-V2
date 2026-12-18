from uuid import uuid4

import pytest

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.embedding_repository import SemanticEmbeddingRepository
from celeste.memory.semantic.vector_search import SemanticVectorSearch
from celeste.memory.semantic.text_search import SemanticTextSearch
from celeste.memory.semantic.hybrid_search import SemanticHybridSearch


@pytest.fixture
def database(tmp_path):

    database = MemoryDatabase(
        tmp_path / "memory.db",
        str(uuid4()),
    )

    database.create()

    return database


@pytest.fixture
def dataset(database):

    repository = SemanticRepository(database)

    embeddings = SemanticEmbeddingRepository(
        database
    )

    first = repository.add_observation(
        "Kenya pesa 16 kilos."
    )

    second = repository.add_observation(
        "El usuario trabaja como programador."
    )

    third = repository.add_observation(
        "Kenya fue al veterinario."
    )

    embeddings.save(
        first,
        "bge-m3",
        [1.0, 0.0],
    )

    embeddings.save(
        second,
        "bge-m3",
        [0.0, 1.0],
    )

    # La tercera observacion no tiene embedding.

    return first, second, third


def test_semantic_vector_search(
    database,
    dataset,
):

    first, second, _ = dataset

    search = SemanticVectorSearch(database)

    result = search.search(
        [1.0, 0.0],
        "bge-m3",
    )

    assert [
        row["observation_id"]
        for row in result
    ] == [
        first,
        second,
    ]

    assert result[0]["score"] == pytest.approx(1.0)


def test_semantic_text_search(
    database,
    dataset,
):

    first, _, third = dataset

    search = SemanticTextSearch(database)

    results = search.search("Kenya")

    assert {
        row["observation_id"]
        for row in results
    } == {
        first,
        third,
    }


def test_semantic_hybrid_search(
    database,
    dataset,
):

    first, _, third = dataset

    search = SemanticHybridSearch(
        SemanticVectorSearch(database),
        SemanticTextSearch(database),
    )

    results = search.search(
        "Kenya",
        [1.0, 0.0],
        "bge-m3",
    )

    assert results[0]["observation_id"] == first

    assert third in [
        row["observation_id"]
        for row in results
    ]


def test_semantic_search_preserves_metadata(
    database,
    dataset,
):

    first, _, _ = dataset

    search = SemanticVectorSearch(database)

    result = search.search(
        [1.0, 0.0],
        "bge-m3",
        limit=1,
    )[0]

    assert result["observation_id"] == first

    assert result["users_id"] == database.user_id

    assert result["content"] == (
        "Kenya pesa 16 kilos."
    )

    assert result["created_at"]

    assert "message_id" not in result
    assert "role" not in result


def test_semantic_vector_filters_model(
    database,
    dataset,
):

    search = SemanticVectorSearch(database)

    assert search.search(
        [1.0, 0.0],
        "unknown-model",
    ) == []


def test_semantic_vector_filters_dimensions(
    database,
    dataset,
):

    search = SemanticVectorSearch(database)

    assert search.search(
        [1.0, 0.0, 0.0],
        "bge-m3",
    ) == []


def test_semantic_search_is_independent_of_episodic(
    database,
):

    episodic = EpisodicRepository(database)

    semantic = SemanticRepository(database)

    episodic_id = episodic.add_message(
        "user",
        "Kenya pesa 16 kilos.",
    )

    observation_id = semantic.add_observation(
        "El usuario trabaja como programador."
    )

    assert episodic_id == observation_id

    search = SemanticTextSearch(database)

    assert search.search("Kenya") == []


def test_semantic_hybrid_rejects_mixed_memories(
    database,
    tmp_path,
):

    other_database = MemoryDatabase(
        tmp_path / "other.db",
        str(uuid4()),
    )

    other_database.create()

    with pytest.raises(
        ValueError,
        match="same memory database",
    ):

        SemanticHybridSearch(
            SemanticVectorSearch(database),
            SemanticTextSearch(other_database),
        )


def test_foreign_observations_do_not_change_results(
    database,
    dataset,
    tmp_path,
):

    other_database = MemoryDatabase(
        tmp_path / "other.db",
        str(uuid4()),
    )

    other_database.create()

    other_semantic = SemanticRepository(
        other_database
    )

    other_embeddings = SemanticEmbeddingRepository(
        other_database
    )

    vector = SemanticVectorSearch(database)
    text = SemanticTextSearch(database)

    hybrid = SemanticHybridSearch(
        vector,
        text,
    )

    before = (
        vector.search(
            [1.0, 0.0],
            "bge-m3",
        ),
        text.search("Kenya"),
        hybrid.search(
            "Kenya",
            [1.0, 0.0],
            "bge-m3",
        ),
    )

    for index in range(100):

        observation_id = other_semantic.add_observation(
            f"Kenya pesa {index} kilos."
        )

        other_embeddings.save(
            observation_id,
            "bge-m3",
            [1.0, 0.0],
        )

    after = (
        vector.search(
            [1.0, 0.0],
            "bge-m3",
        ),
        text.search("Kenya"),
        hybrid.search(
            "Kenya",
            [1.0, 0.0],
            "bge-m3",
        ),
    )

    assert before == after