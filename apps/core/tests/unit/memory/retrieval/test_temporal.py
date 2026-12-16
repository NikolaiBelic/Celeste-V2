
from datetime import datetime

import pytest

from celeste.memory.retrieval.temporal import TemporalResolver


@pytest.fixture
def resolver():
    return TemporalResolver()


@pytest.fixture
def reference():
    return datetime(2026, 12, 14, 12, 0)


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("ayer", ("2026-12-13", "2026-12-14")),
        ("anteayer", ("2026-12-12", "2026-12-13")),
        ("hoy", ("2026-12-14", "2026-12-15")),
        ("mañana", ("2026-12-15", "2026-12-16")),
        ("en junio", ("2026-06-01", "2026-07-01")),
        ("en febrero", ("2026-02-01", "2026-03-01")),
        ("el 24 de junio", ("2026-06-24", "2026-06-25")),
        ("26 de junio", ("2026-06-26", "2026-06-27")),
        ("la semana pasada", ("2026-12-07", "2026-12-14")),
        ("el mes pasado", ("2026-11-01", "2026-12-01")),
        ("el año pasado", ("2025-01-01", "2026-01-01")),
        ("hace tres años", ("2023-01-01", "2024-01-01")),
        ("hace dos semanas", ("2026-11-30", "2026-12-07")),
        ("hace cinco días", ("2026-12-09", "2026-12-10")),
        ("junio de 2024", ("2024-06-01", "2024-07-01")),
        ("diciembre", ("2026-12-01", "2027-01-01")),
        ("2024", ("2024-01-01", "2025-01-01")),
    ],
)
def test_resolve_temporal_expression(
    resolver,
    reference,
    expression,
    expected,
):
    assert resolver.resolve(expression, reference) == expected


@pytest.mark.parametrize(
    "expression",
    [
        None,
        "",
        "   ",
        "actualmente",
        "antes",
        "aquel fin de semana",
        "alguna vez",
    ],
)
def test_unresolved_expression(
    resolver,
    reference,
    expression,
):
    assert resolver.resolve(expression, reference) is None


def test_cross_year_boundary(resolver):

    reference = datetime(2027, 1, 1, 12, 0)

    assert resolver.resolve("ayer", reference) == (
        "2026-12-31",
        "2027-01-01",
    )


def test_leap_year(resolver):

    reference = datetime(2024, 3, 1, 12, 0)

    assert resolver.resolve("ayer", reference) == (
        "2024-02-29",
        "2024-03-01",
    )


def test_normalization(resolver):

    assert resolver.normalize("Hace TRES años") == "hace 3 años"


def test_normalization_removes_article(resolver):

    assert resolver.normalize("El 24 de junio") == "24 de junio"
