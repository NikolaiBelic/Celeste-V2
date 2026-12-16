
import pytest

from unittest.mock import Mock

from celeste.memory.episodic.vector_search import SemanticSearch
from celeste.memory.episodic.text_search import TextSearch
from celeste.memory.episodic.hybrid_search import HybridSearch


@pytest.fixture
def searches():
    semantic = Mock(spec=SemanticSearch)
    text = Mock(spec=TextSearch)

    semantic.search.return_value = []
    text.search.return_value = []

    hybrid = HybridSearch(semantic, text)

    return hybrid, semantic, text


def make_result(message_id, content, score=0.5):
    return {
        "message_id": message_id,
        "conversation_id": 1,
        "role": "user",
        "content": content,
        "created_at": "2026-01-01T10:00:00",
        "score": score,
    }


def test_hybrid_combines_both_searches(searches):
    hybrid, semantic, text = searches

    semantic.search.return_value = [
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
    hybrid, semantic, text = searches

    message = make_result(1, "Kenya pesa 16 kilos.")

    semantic.search.return_value = [message]
    text.search.return_value = [message]

    results = hybrid.search(
        "Kenya",
        [1.0, 0.0],
        model="test-model",
    )

    assert len(results) == 1
    assert results[0]["message_id"] == 1


def test_hybrid_prioritizes_shared_results(searches):
    hybrid, semantic, text = searches

    semantic.search.return_value = [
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
    hybrid, semantic, text = searches

    message = make_result(1, "Kenya pesa 16 kilos.")

    semantic.search.return_value = [message]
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
    hybrid, semantic, text = searches

    semantic.search.return_value = [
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
    hybrid, semantic, text = searches

    hybrid.search(
        "Kenya",
        [1.0, 0.0],
        model="test-model",
        limit=3,
    )

    semantic.search.assert_called_once_with(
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
    hybrid, semantic, _ = searches

    message = make_result(1, "Me llamo Nico.")

    semantic.search.return_value = [message]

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
            Mock(spec=SemanticSearch),
            Mock(spec=TextSearch),
            rank_constant=0,
        )
