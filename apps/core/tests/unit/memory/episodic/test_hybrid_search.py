
from unittest.mock import Mock

import pytest

from celeste.storage.database import Database
from celeste.users import UserRepository
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository
from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.text_search import TextSearch
from celeste.memory.episodic.hybrid_search import HybridSearch


USER_ID = 10


@pytest.fixture
def searches():

    vector = Mock(spec=VectorSearch)
    text = Mock(spec=TextSearch)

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
        USER_ID,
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
        USER_ID,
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
        USER_ID,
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
        USER_ID,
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
        USER_ID,
        "Mensaje",
        [1.0, 0.0],
        model="test-model",
        limit=3,
    )

    assert len(results) == 3


def test_hybrid_requests_more_candidates(searches):
    hybrid, vector, text = searches

    hybrid.search(
        USER_ID,
        "Kenya",
        [1.0, 0.0],
        model="test-model",
        limit=3,
    )

    vector.search.assert_called_once_with(
        USER_ID,
        [1.0, 0.0],
        model="test-model",
        limit=9,
    )

    text.search.assert_called_once_with(
        USER_ID,
        "Kenya",
        limit=9,
    )


def test_hybrid_handles_empty_results(searches):
    hybrid, _, _ = searches

    results = hybrid.search(
        USER_ID,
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
        USER_ID,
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
        USER_ID,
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
            USER_ID,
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
        USER_ID,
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
        USER_ID,
        "Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    assert message == original


def test_hybrid_supports_custom_rank_constant():

    vector = Mock(spec=VectorSearch)
    text = Mock(spec=TextSearch)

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
        USER_ID,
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
        USER_ID,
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
        users_id=999,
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
            USER_ID,
            "Mensaje",
            [1.0, 0.0],
            model="test-model",
        )


def test_hybrid_real_multiuser_search(tmp_path):

    database = Database(
        tmp_path / "hybrid_test.db"
    )

    database.initialize()

    users = UserRepository(database)
    messages = EpisodicRepository(database)
    embeddings = EmbeddingRepository(database)

    nico = users.create("Nico", is_admin=True)
    pablo = users.create("Pablo")

    first = messages.add_message(
        nico.id,
        "user",
        "Kenya pesa 16 kilos.",
    )

    second = messages.add_message(
        pablo.id,
        "user",
        "Kenya Kenya Kenya.",
    )

    third = messages.add_message(
        nico.id,
        "user",
        "Trabajo como desarrollador.",
    )

    embeddings.save(
        nico.id,
        first,
        "test-model",
        [0.8, 0.6],
    )

    embeddings.save(
        pablo.id,
        second,
        "test-model",
        [1.0, 0.0],
    )

    embeddings.save(
        nico.id,
        third,
        "test-model",
        [0.0, 1.0],
    )

    hybrid = HybridSearch(
        VectorSearch(database),
        TextSearch(database),
    )

    nico_results = hybrid.search(
        nico.id,
        "Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    pablo_results = hybrid.search(
        pablo.id,
        "Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    assert [
        result["message_id"]
        for result in nico_results
    ] == [first, third]

    assert [
        result["message_id"]
        for result in pablo_results
    ] == [second]

    assert all(
        result["users_id"] == nico.id
        for result in nico_results
    )

    assert all(
        result["users_id"] == pablo.id
        for result in pablo_results
    )

    assert nico_results[0]["score"] == pytest.approx(
        2 / 61
    )
