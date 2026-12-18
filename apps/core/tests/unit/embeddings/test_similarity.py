import pytest

from celeste.embeddings.similarity import cosine_similarity


def test_identical_vectors():
    similarity = cosine_similarity(
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0],
    )

    assert similarity == pytest.approx(1.0)


def test_orthogonal_vectors():
    similarity = cosine_similarity(
        [1.0, 0.0],
        [0.0, 1.0],
    )

    assert similarity == pytest.approx(0.0)


def test_opposite_vectors():
    similarity = cosine_similarity(
        [1.0, 0.0],
        [-1.0, 0.0],
    )

    assert similarity == pytest.approx(-1.0)


def test_different_dimensions():
    with pytest.raises(ValueError):
        cosine_similarity(
            [1.0, 2.0],
            [1.0, 2.0, 3.0],
        )


def test_empty_vectors():
    with pytest.raises(ValueError):
        cosine_similarity([], [])


def test_zero_norm():
    with pytest.raises(ValueError):
        cosine_similarity(
            [0.0, 0.0],
            [1.0, 2.0],
        )

def test_similarity_with_precomputed_norm():

    from celeste.embeddings.similarity import vector_norm

    a = [1.0, 2.0, 3.0]
    b = [4.0, 5.0, 6.0]

    expected = cosine_similarity(a, b)

    result = cosine_similarity(
        a,
        b,
        norm_a=vector_norm(a),
    )

    assert result == pytest.approx(expected)


def test_similarity_accepts_tuples():

    result = cosine_similarity(
        (1.0, 2.0, 3.0),
        (1.0, 2.0, 3.0),
    )

    assert result == pytest.approx(1.0)


def test_similarity_rejects_zero_precomputed_norm():

    with pytest.raises(
        ValueError,
        match="Embedding norm cannot be zero",
    ):
        cosine_similarity(
            [1.0, 2.0],
            [3.0, 4.0],
            norm_a=0.0,
        )


def test_optimized_similarity_matches_original_algorithm():

    import random

    from math import sqrt

    rng = random.Random(42)

    for _ in range(20):

        a = [
            rng.uniform(-1.0, 1.0)
            for _ in range(1024)
        ]

        b = [
            rng.uniform(-1.0, 1.0)
            for _ in range(1024)
        ]

        dot = sum(
            x * y
            for x, y in zip(a, b)
        )

        norm_a = sqrt(
            sum(x * x for x in a)
        )

        norm_b = sqrt(
            sum(y * y for y in b)
        )

        expected = dot / (norm_a * norm_b)

        result = cosine_similarity(a, b)

        assert result == pytest.approx(
            expected,
            abs=1e-12,
            rel=1e-12,
        )