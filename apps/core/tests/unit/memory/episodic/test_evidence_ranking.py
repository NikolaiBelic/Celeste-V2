
from unittest.mock import Mock

import pytest

from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.retriever import MemoryRetriever


USER_ID = "00000000-0000-4000-8000-000000000001"


def make_search():

    search = Mock(spec=VectorSearch)
    search.database = Mock(user_id=USER_ID)
    return search


def make_result(message_id, content, score):

    return {
        "message_id": message_id,
        "users_id": USER_ID,
        "role": "user",
        "content": content,
        "created_at": "2026-12-15T10:00:00",
        "score": score,
    }


@pytest.fixture
def retriever():

    search = make_search()

    return MemoryRetriever(search)


def test_question_score_is_penalized(retriever):

    results = retriever._rank_candidates([
        make_result(1, "¿Cómo me llamo?", 1.0),
    ])

    assert results[0]["adjusted_score"] == pytest.approx(0.7)


def test_statement_score_is_preserved(retriever):

    results = retriever._rank_candidates([
        make_result(1, "Me llamo Nico.", 0.8),
    ])

    assert results[0]["adjusted_score"] == pytest.approx(0.8)


def test_original_score_is_preserved(retriever):

    results = retriever._rank_candidates([
        make_result(1, "¿Cómo me llamo?", 0.9),
    ])

    assert results[0]["score"] == 0.9


def test_statement_can_outrank_question(retriever):

    results = retriever._rank_candidates([
        make_result(1, "¿Cómo me llamo?", 1.0),
        make_result(2, "Me llamo Nico.", 0.8),
    ])

    assert results[0]["message_id"] == 2


def test_question_is_not_removed(retriever):

    results = retriever._rank_candidates([
        make_result(1, "¿Cómo me llamo?", 1.0),
    ])

    assert len(results) == 1


def test_penalty_can_be_disabled():

    retriever = MemoryRetriever(
        make_search(),
        question_factor=1.0,
    )

    results = retriever._rank_candidates([
        make_result(1, "¿Cómo me llamo?", 0.9),
    ])

    assert results[0]["adjusted_score"] == pytest.approx(0.9)


def test_custom_question_factor():

    retriever = MemoryRetriever(
        make_search(),
        question_factor=0.5,
    )

    results = retriever._rank_candidates([
        make_result(1, "¿Cómo me llamo?", 0.8),
    ])

    assert results[0]["adjusted_score"] == pytest.approx(0.4)


@pytest.mark.parametrize("factor", [0, -0.5, 1.1])
def test_invalid_question_factor(factor):

    with pytest.raises(ValueError):

        MemoryRetriever(
            make_search(),
            question_factor=factor,
        )


def test_ranking_does_not_mutate_candidates(retriever):

    original = make_result(
        1,
        "¿Cómo me llamo?",
        1.0,
    )

    retriever._rank_candidates([original])

    assert "adjusted_score" not in original


def test_empty_candidates(retriever):

    assert retriever._rank_candidates([]) == []


def test_global_retrieval_applies_penalty(retriever):

    retriever.search.search.return_value = [
        make_result(1, "¿Cómo me llamo?", 1.0),
        make_result(2, "Me llamo Nico.", 0.8),
    ]

    results = retriever.retrieve(
        [1.0],
        model="bge-m3",
        limit=1,
    )

    assert results[0]["message_id"] == 2


def test_temporal_retrieval_applies_penalty(retriever):

    retriever.search.search.side_effect = [
        [],
        [
            make_result(1, "¿Dónde estaba?", 1.0),
            make_result(2, "Estaba en Asturias.", 0.9),
            make_result(3, "Visité Covadonga.", 0.8),
        ],
    ]

    results = retriever.retrieve(
        [1.0],
        model="bge-m3",
        limit=5,
        date_from="2026-06-01",
        date_to="2026-07-01",
    )

    assert [
        result["message_id"]
        for result in results
    ] == [2, 3, 1]
