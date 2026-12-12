from math import sqrt


def cosine_similarity(
    a: list[float],
    b: list[float],
) -> float:

    if len(a) != len(b):
        raise ValueError(
            "Embeddings must have the same dimensions"
        )

    if not a:
        raise ValueError(
            "Embeddings cannot be empty"
        )

    dot = sum(x * y for x, y in zip(a, b))

    norm_a = sqrt(sum(x * x for x in a))
    norm_b = sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        raise ValueError(
            "Embedding norm cannot be zero"
        )

    return dot / (norm_a * norm_b)