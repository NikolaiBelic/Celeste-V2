def read_integer(value) -> int | None:

    if type(value) is int and value >= 0:

        return value

    return None


def read_text(value) -> str | None:

    if isinstance(value, str):

        return value

    return None


def milliseconds(value) -> float | None:

    duration = read_integer(value)

    if duration is None:

        return None

    return duration / 1_000_000


def tokens_per_second(
    tokens: int | None,
    duration_ms: float | None,
) -> float | None:

    if (
        tokens is None
        or duration_ms is None
        or duration_ms <= 0
    ):

        return None

    return tokens * 1000 / duration_ms
