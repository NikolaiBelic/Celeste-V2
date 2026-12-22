
import struct

from contextlib import closing
from pathlib import Path
from uuid import uuid4
from unittest.mock import Mock

import pytest

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository
from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.text_search import TextSearch
from celeste.memory.episodic.hybrid_search import HybridSearch


USER_ID = "00000000-0000-4000-8000-000000000001"


@pytest.fixture
def searches():

    vector = Mock(spec=VectorSearch)
    text = Mock(spec=TextSearch)

    database = MemoryDatabase(
        Path("mock.db"), USER_ID
    )

    vector.database = database
    text.database = database

    vector.search.return_value = []
    text.search.return_value = []

    hybrid = HybridSearch(vector, text)

    return hybrid, vector, text


def make_result(
    message_id,
    content,
    score=0.5,
    users_id=USER_ID,
):
    return {
        "message_id": message_id,
        "users_id": users_id,
        "role": "user",
        "content": content,
        "created_at": "2026-01-01T10:00:00+00:00",
        "score": score,
    }


def test_hybrid_combines_both_searches(searches):
    hybrid, vector, text = searches

    vector.search.return_value = [
        make_result(1, "Mi perro pesa 16 kilos."),
    ]

    text.search.return_value = [
        make_result(2, "Mi perro se llama Kenya."),
    ]

    results = hybrid.search(
        "Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    assert len(results) == 2

    assert {
        result["message_id"]
        for result in results
    } == {1, 2}


def test_hybrid_removes_duplicate_messages(searches):
    hybrid, vector, text = searches

    message = make_result(
        1, "Kenya pesa 16 kilos."
    )

    vector.search.return_value = [message]
    text.search.return_value = [message]

    results = hybrid.search(
        "Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    assert len(results) == 1
    assert results[0]["message_id"] == 1


def test_hybrid_prioritizes_shared_results(searches):
    hybrid, vector, text = searches

    vector.search.return_value = [
        make_result(1, "Mi perro ha engordado."),
        make_result(2, "Kenya pesa 16 kilos."),
    ]

    text.search.return_value = [
        make_result(3, "Kenya ha comido."),
        make_result(2, "Kenya pesa 16 kilos."),
    ]

    results = hybrid.search(
        "Cuánto pesa Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    assert results[0]["message_id"] == 2


def test_hybrid_calculates_rrf_score(searches):
    hybrid, vector, text = searches

    message = make_result(
        1, "Kenya pesa 16 kilos."
    )

    vector.search.return_value = [message]
    text.search.return_value = [message]

    results = hybrid.search(
        "Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    assert results[0]["score"] == pytest.approx(
        2 / 61
    )


def test_hybrid_respects_limit(searches):
    hybrid, vector, _ = searches

    vector.search.return_value = [
        make_result(i, f"Mensaje {i}")
        for i in range(1, 10)
    ]

    results = hybrid.search(
        "Mensaje",
        [1.0, 0.0],
        model="test-model",
        limit=3,
    )

    assert len(results) == 3


def test_hybrid_requests_more_candidates(searches):
    hybrid, vector, text = searches

    hybrid.search(
        "Kenya",
        [1.0, 0.0],
        model="test-model",
        limit=3,
    )

    vector.search.assert_called_once_with(
        [1.0, 0.0],
        model="test-model",
        limit=9,
    )

    text.search.assert_called_once_with(
        "Kenya",
        limit=9,
    )


def test_hybrid_handles_empty_results(searches):
    hybrid, _, _ = searches

    results = hybrid.search(
        "Asturias",
        [1.0, 0.0],
        model="test-model",
    )

    assert results == []


def test_hybrid_handles_only_text_results(searches):
    hybrid, _, text = searches

    text.search.return_value = [
        make_result(1, "Estuve en Asturias."),
    ]

    results = hybrid.search(
        "Asturias",
        [1.0, 0.0],
        model="test-model",
    )

    assert len(results) == 1
    assert results[0]["message_id"] == 1


def test_hybrid_preserves_metadata(searches):
    hybrid, vector, _ = searches

    message = make_result(
        1, "Me llamo Nico."
    )

    vector.search.return_value = [message]

    result = hybrid.search(
        "Nombre",
        [1.0, 0.0],
        model="test-model",
    )[0]

    for key in message:
        if key != "score":
            assert result[key] == message[key]


def test_hybrid_rejects_invalid_limit(searches):
    hybrid, _, _ = searches

    with pytest.raises(ValueError):
        hybrid.search(
            "Kenya",
            [1.0, 0.0],
            model="test-model",
            limit=0,
        )


def test_hybrid_rejects_invalid_rank_constant():

    with pytest.raises(ValueError):
        HybridSearch(
            Mock(spec=VectorSearch),
            Mock(spec=TextSearch),
            rank_constant=0,
        )


def test_hybrid_handles_only_vector_results(searches):
    hybrid, vector, _ = searches

    vector.search.return_value = [
        make_result(1, "Me gusta programar."),
    ]

    results = hybrid.search(
        "Desarrollo de software",
        [1.0, 0.0],
        model="test-model",
    )

    assert len(results) == 1
    assert results[0]["message_id"] == 1


def test_hybrid_does_not_mutate_original_results(
    searches,
):
    hybrid, vector, text = searches

    message = make_result(
        1,
        "Kenya pesa 16 kilos.",
        score=0.8,
    )

    original = message.copy()

    vector.search.return_value = [message]
    text.search.return_value = [message]

    hybrid.search(
        "Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    assert message == original


def test_hybrid_supports_custom_rank_constant():

    vector = Mock(spec=VectorSearch)
    text = Mock(spec=TextSearch)

    database = MemoryDatabase(
        Path("mock.db"), USER_ID
    )

    vector.database = database
    text.database = database

    message = make_result(
        1, "Kenya pesa 16 kilos."
    )

    vector.search.return_value = [message]
    text.search.return_value = [message]

    hybrid = HybridSearch(
        vector,
        text,
        rank_constant=20,
    )

    results = hybrid.search(
        "Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    assert results[0]["score"] == pytest.approx(
        2 / 21
    )


def test_hybrid_breaks_score_ties_by_message_id(
    searches,
):
    hybrid, vector, text = searches

    vector.search.return_value = [
        make_result(1, "Primer mensaje."),
    ]

    text.search.return_value = [
        make_result(2, "Segundo mensaje."),
    ]

    results = hybrid.search(
        "Mensaje",
        [1.0, 0.0],
        model="test-model",
    )

    assert [
        result["message_id"]
        for result in results
    ] == [2, 1]


@pytest.mark.parametrize(
    "source",
    ["vector", "text"],
)
def test_hybrid_rejects_foreign_results(
    searches,
    source,
):
    hybrid, vector, text = searches

    foreign_message = make_result(
        1,
        "Mensaje de otro usuario.",
        users_id=str(uuid4()),
    )

    if source == "vector":
        vector.search.return_value = [
            foreign_message
        ]
    else:
        text.search.return_value = [
            foreign_message
        ]

    with pytest.raises(
        RuntimeError,
        match="belonging to another user",
    ):
        hybrid.search(
            "Mensaje",
            [1.0, 0.0],
            model="test-model",
        )

def test_hybrid_real_multiuser_search(tmp_path):

    nico_db = MemoryDatabase(
        tmp_path / "nico.db",
        str(uuid4()),
    )

    pablo_db = MemoryDatabase(
        tmp_path / "pablo.db",
        str(uuid4()),
    )

    nico_db.create()
    pablo_db.create()

    nico_messages = EpisodicRepository(nico_db)
    pablo_messages = EpisodicRepository(pablo_db)

    nico_embeddings = EmbeddingRepository(nico_db)
    pablo_embeddings = EmbeddingRepository(pablo_db)

    first = nico_messages.add_message(
        "user",
        "Kenya pesa 16 kilos.",
    )

    second = pablo_messages.add_message(
        "user",
        "Kenya Kenya Kenya.",
    )

    third = nico_messages.add_message(
        "user",
        "Trabajo como desarrollador.",
    )

    nico_embeddings.save(
        first, "test-model", [0.8, 0.6]
    )

    pablo_embeddings.save(
        second, "test-model", [1.0, 0.0]
    )

    nico_embeddings.save(
        third, "test-model", [0.0, 1.0]
    )

    nico_search = HybridSearch(
        VectorSearch(nico_db),
        TextSearch(nico_db),
    )

    pablo_search = HybridSearch(
        VectorSearch(pablo_db),
        TextSearch(pablo_db),
    )

    nico_results = nico_search.search(
        "Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    pablo_results = pablo_search.search(
        "Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    assert first == second

    assert [
        result["message_id"]
        for result in nico_results
    ] == [first, third]

    assert [
        result["message_id"]
        for result in pablo_results
    ] == [second]

    assert all(
        result["users_id"] == nico_db.user_id
        for result in nico_results
    )

    assert all(
        result["users_id"] == pablo_db.user_id
        for result in pablo_results
    )

    assert (
        nico_results[0]["content"]
        == "Kenya pesa 16 kilos."
    )

    assert (
        pablo_results[0]["content"]
        == "Kenya Kenya Kenya."
    )

    assert nico_results[0]["score"] == pytest.approx(
        2 / 61
    )


def test_hybrid_rejects_different_memory_owners(tmp_path):

    nico_db = MemoryDatabase(
        tmp_path / "nico.db",
        str(uuid4()),
    )

    pablo_db = MemoryDatabase(
        tmp_path / "pablo.db",
        str(uuid4()),
    )

    with pytest.raises(
        ValueError,
        match="same memory database",
    ):
        HybridSearch(
            VectorSearch(nico_db),
            TextSearch(pablo_db),
        )


def test_hybrid_rejects_different_database_paths(tmp_path):

    user_id = str(uuid4())

    first_db = MemoryDatabase(
        tmp_path / "first.db",
        user_id,
    )

    second_db = MemoryDatabase(
        tmp_path / "second.db",
        user_id,
    )

    with pytest.raises(
        ValueError,
        match="same memory database",
    ):
        HybridSearch(
            VectorSearch(first_db),
            TextSearch(second_db),
        )


def test_hybrid_ranking_is_independent_of_other_memories(
    tmp_path,
):

    nico_db = MemoryDatabase(
        tmp_path / "nico.db",
        str(uuid4()),
    )

    pablo_db = MemoryDatabase(
        tmp_path / "pablo.db",
        str(uuid4()),
    )

    nico_db.create()
    pablo_db.create()

    messages = EpisodicRepository(nico_db)
    embeddings = EmbeddingRepository(nico_db)

    records = [
        ("Kenya pesa 16 kilos.", [0.8, 0.6]),
        ("Kenya tiene seis anos.", [0.6, 0.8]),
        ("Estuve de vacaciones en Asturias.", [1.0, 0.0]),
        ("Trabajo como desarrollador.", [0.0, 1.0]),
    ]

    for content, vector in records:

        message_id = messages.add_message(
            "user",
            content,
        )

        embeddings.save(
            message_id,
            "test-model",
            vector,
        )

    vector_search = VectorSearch(nico_db)
    text_search = TextSearch(nico_db)

    hybrid = HybridSearch(
        vector_search,
        text_search,
    )

    query = "Kenya Asturias"
    query_vector = [1.0, 0.0]
    model = "test-model"

    vector_before = vector_search.search(
        query_vector, model
    )

    text_before = text_search.search(query)

    hybrid_before = hybrid.search(
        query, query_vector, model
    )

    assert vector_before
    assert text_before
    assert hybrid_before

    timestamp = "2026-01-01T10:00:00+00:00"

    with closing(pablo_db.connect()) as connection:

        connection.executemany(
            """
            INSERT INTO episodic_messages (
                role,
                content,
                created_at
            )
            VALUES ('user', ?, ?)
            """,
            (
                (
                    f"Kenya Kenya Asturias recuerdo {i}",
                    timestamp,
                )
                for i in range(10_000)
            ),
        )

        connection.execute(
            """
            INSERT INTO episodic_embeddings (
                episodic_messages_id,
                model,
                dimensions,
                vector,
                created_at
            )
            SELECT id, ?, 2, ?, ?
            FROM episodic_messages
            """,
            (
                model,
                struct.pack("<2f", 1.0, 0.0),
                timestamp,
            ),
        )

        connection.commit()

        count = connection.execute(
            "SELECT COUNT(*) FROM episodic_messages"
        ).fetchone()[0]

        assert count == 10_000

    pablo_search = HybridSearch(
        VectorSearch(pablo_db),
        TextSearch(pablo_db),
    )

    assert pablo_search.search(
        query, query_vector, model
    )

    assert vector_before == vector_search.search(
        query_vector, model
    )

    assert text_before == text_search.search(query)

    assert hybrid_before == hybrid.search(
        query, query_vector, model
    )

@pytest.mark.parametrize(
    "date_from,date_to,expected_indices",
    [
        (
            "2026-06-01T00:00:00+00:00",
            None,
            [1, 2],
        ),
        (
            None,
            "2026-07-01T00:00:00+00:00",
            [0, 1],
        ),
        (
            "2026-06-01T00:00:00+00:00",
            "2026-07-01T00:00:00+00:00",
            [1],
        ),
    ],
)
def test_hybrid_temporal_filters(
    tmp_path,
    date_from,
    date_to,
    expected_indices,
):

    from uuid import uuid4
    from contextlib import closing

    from celeste.memory.database import MemoryDatabase
    from celeste.memory.episodic.repository import EpisodicRepository
    from celeste.memory.episodic.embedding_repository import EmbeddingRepository
    from celeste.memory.episodic.vector_search import VectorSearch
    from celeste.memory.episodic.text_search import TextSearch

    database = MemoryDatabase(
        tmp_path / "memory.db",
        str(uuid4()),
    )

    database.create()

    messages = EpisodicRepository(database)
    embeddings = EmbeddingRepository(database)

    records = [
        (
            "Kenya fue al veterinario en mayo.",
            "2026-05-15T00:00:00+00:00",
            [1.0, 0.0],
        ),
        (
            "Kenya fue al veterinario en junio.",
            "2026-06-01T00:00:00+00:00",
            [0.8, 0.6],
        ),
        (
            "Kenya fue al veterinario en julio.",
            "2026-07-01T00:00:00+00:00",
            [1.0, 0.0],
        ),
    ]

    message_ids = []

    for content, created_at, vector in records:

        message_id = messages.add_message(
            "user",
            content,
        )

        embeddings.save(
            message_id,
            "bge-m3",
            vector,
        )

        with closing(database.connect()) as connection:

            connection.execute(
                """
                UPDATE episodic_messages
                SET created_at = ?
                WHERE id = ?
                """,
                (created_at, message_id),
            )

            connection.commit()

        message_ids.append(message_id)

    vector_search = VectorSearch(database)
    text_search = TextSearch(database)

    hybrid = HybridSearch(
        vector_search,
        text_search,
    )

    expected_ids = {
        message_ids[index]
        for index in expected_indices
    }

    text_results = text_search.search(
        "Kenya veterinario",
        limit=10,
        date_from=date_from,
        date_to=date_to,
    )

    hybrid_results = hybrid.search(
        "Kenya veterinario",
        [1.0, 0.0],
        model="bge-m3",
        limit=10,
        date_from=date_from,
        date_to=date_to,
    )

    assert {
        result["message_id"]
        for result in text_results
    } == expected_ids

    assert {
        result["message_id"]
        for result in hybrid_results
    } == expected_ids

    assert all(
        result["users_id"] == database.user_id
        for result in hybrid_results
    )


def test_hybrid_weighted_vector_ranking(searches):

    _, vector, text = searches

    # A lexical-only hit no longer ties a vector-only hit.
    vector.search.return_value = [make_result(1, "Julia estudia nutrición.")]
    text.search.return_value = [make_result(2, "Mi madre está en casa.")]

    hybrid = HybridSearch(vector, text, vector_weight=2.0)

    results = hybrid.search("Estudios de mi pareja", [1.0, 0.0], model="test-model")

    assert [r["message_id"] for r in results] == [1, 2]
    assert results[0]["score"] == pytest.approx(2 / 61)
    assert results[1]["score"] == pytest.approx(1 / 61)


def test_hybrid_weighted_rank_fusion(searches):

    _, vector, text = searches
    vector.search.return_value = [make_result(1, "A"), make_result(2, "B")]
    text.search.return_value = [make_result(2, "B"), make_result(1, "A")]

    hybrid = HybridSearch(vector, text, vector_weight=2, text_weight=1)

    results = hybrid.search("test", [1, 0], model="test-model")

    assert [r["message_id"] for r in results] == [1, 2]
    assert results[0]["score"] == pytest.approx(2 / 61 + 1 / 62)
    assert results[1]["score"] == pytest.approx(2 / 62 + 1 / 61)


@pytest.mark.parametrize("weight", [0, -1, True, float("nan"), float("inf"), "2"])
def test_hybrid_rejects_invalid_weights(searches, weight):

    _, vector, text = searches

    with pytest.raises(ValueError, match="RRF weights"):
        HybridSearch(vector, text, vector_weight=weight)

    with pytest.raises(ValueError, match="RRF weights"):
        HybridSearch(vector, text, text_weight=weight)
