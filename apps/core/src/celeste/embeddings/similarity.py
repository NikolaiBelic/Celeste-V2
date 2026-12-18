import numpy as np

from math import sqrt, sumprod
from collections.abc import Sequence

def vector_norm(
    vector: Sequence[float],
) -> float:

    if not vector:
        raise ValueError(
            "Embeddings cannot be empty"
        )

    norm = sqrt(
        sumprod(vector, vector)
    )

    if norm == 0:
        raise ValueError(
            "Embedding norm cannot be zero"
        )

    return norm


def cosine_similarity(
    a: Sequence[float],
    b: Sequence[float],
    *,
    norm_a: float | None = None,
) -> float:

    if len(a) != len(b):
        raise ValueError(
            "Embeddings must have the same dimensions"
        )

    if not a:
        raise ValueError(
            "Embeddings cannot be empty"
        )

    if norm_a is None:

        norm_a = vector_norm(a)

    elif norm_a <= 0:

        raise ValueError(
            "Embedding norm cannot be zero"
        )

    norm_b = vector_norm(b)

    dot = sumprod(a, b)

    return dot / (norm_a * norm_b)

def cosine_similarity_batch(
    query: np.ndarray,
    vectors: np.ndarray,
    *,
    query_norm: float,
) -> np.ndarray:

    if query.ndim != 1 or vectors.ndim != 2:
        raise ValueError("Invalid embedding shape")

    if query.size == 0:
        raise ValueError("Embeddings cannot be empty")

    if query.size != vectors.shape[1]:
        raise ValueError(
            "Embeddings must have the same dimensions"
        )

    if query_norm <= 0:
        raise ValueError(
            "Embedding norm cannot be zero"
        )

    norms = np.sqrt(
        np.einsum("ij,ij->i", vectors, vectors)
    )

    if np.any(norms == 0):
        raise ValueError(
            "Embedding norm cannot be zero"
        )

    dots = np.einsum(
        "ij,j->i",
        vectors,
        query,
    )

    return dots / (norms * query_norm)