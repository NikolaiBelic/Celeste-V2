
import pytest

from celeste.memory.episodic.diversity import diversify_results


def make_result(message_id, content, role="user"):

    return {
        "message_id": message_id,
        "role": role,
        "content": content,
        "score": 0.8,
    }


def test_removes_duplicate_content():

    results = [
        make_result(1, "Hola"),
        make_result(2, "Hola"),
        make_result(3, "Me llamo Daniel"),
    ]

    selected = diversify_results(results)

    assert [
        result["message_id"]
        for result in selected
    ] == [1, 3]


def test_preserves_original_order():

    results = [
        make_result(3, "Primero"),
        make_result(1, "Segundo"),
        make_result(2, "Tercero"),
    ]

    assert diversify_results(results) == results


def test_respects_limit():

    results = [
        make_result(1, "Primero"),
        make_result(2, "Segundo"),
        make_result(3, "Tercero"),
    ]

    assert diversify_results(
        results,
        limit=2,
    ) == results[:2]


def test_normalizes_case_and_whitespace():

    results = [
        make_result(1, "Hola"),
        make_result(2, "  HOLA  "),
        make_result(3, "hola"),
    ]

    selected = diversify_results(results)

    assert len(selected) == 1
    assert selected[0]["message_id"] == 1


def test_preserves_different_roles():

    results = [
        make_result(1, "Hola", "user"),
        make_result(2, "Hola", "assistant"),
    ]

    assert diversify_results(results) == results


def test_empty_results():

    assert diversify_results([]) == []


def test_invalid_limit():

    with pytest.raises(ValueError):

        diversify_results([], limit=0)


def test_does_not_modify_original_results():

    results = [
        make_result(1, "Hola"),
        make_result(2, "Hola"),
    ]

    diversify_results(results)

    assert len(results) == 2
