
import json

from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from celeste.providers.fake import FakeLLMProvider
from celeste.memory.retrieval.planner import QueryPlanner


@pytest.fixture
def reference():
    return datetime(2026, 12, 14, 12, 0)


def make_planner(query, temporal_expression=None):

    provider = FakeLLMProvider(
        response=json.dumps({
            "query": query,
            "temporal_expression": temporal_expression,
        })
    )

    return QueryPlanner(provider)


@pytest.mark.asyncio
async def test_rewrites_query():

    planner = make_planner("nombre de mi perro")

    plan = await planner.plan(
        "¿Cómo se llama mi perro?"
    )

    assert plan.query == "nombre de mi perro"

    assert plan.original_query == (
        "¿Cómo se llama mi perro?"
    )


@pytest.mark.asyncio
async def test_resolves_temporal_expression(reference):

    planner = make_planner(
        "actividades que realicé ayer",
        "ayer",
    )

    plan = await planner.plan(
        "¿Qué hice ayer?",
        reference,
    )

    assert plan.temporal_expression == "ayer"
    assert plan.date_from == "2026-12-13"
    assert plan.date_to == "2026-12-14"


@pytest.mark.asyncio
async def test_resolves_month(reference):

    planner = make_planner(
        "vacaciones en junio",
        "en junio",
    )

    plan = await planner.plan(
        "¿Adónde fui de vacaciones en junio?",
        reference,
    )

    assert plan.date_from == "2026-06-01"
    assert plan.date_to == "2026-07-01"


@pytest.mark.asyncio
async def test_query_without_temporal_expression():

    planner = make_planner("nombre de mi pareja")

    plan = await planner.plan(
        "¿Cómo se llama mi pareja?"
    )

    assert plan.temporal_expression is None
    assert plan.date_from is None
    assert plan.date_to is None


@pytest.mark.asyncio
async def test_unresolved_temporal_expression(reference):

    planner = make_planner(
        "actividades de aquel fin de semana",
        "aquel fin de semana",
    )

    plan = await planner.plan(
        "¿Qué hicimos aquel fin de semana?",
        reference,
    )

    assert plan.temporal_expression == (
        "aquel fin de semana"
    )

    assert plan.date_from is None
    assert plan.date_to is None


@pytest.mark.asyncio
async def test_rejects_invented_temporal_expression():

    planner = make_planner(
        "nombre de mi perro",
        "ayer",
    )

    plan = await planner.plan(
        "¿Cómo se llama mi perro?"
    )

    assert plan.temporal_expression is None
    assert plan.date_from is None
    assert plan.date_to is None


@pytest.mark.asyncio
async def test_invalid_json_falls_back():

    provider = FakeLLMProvider(
        response="Esto no es JSON"
    )

    planner = QueryPlanner(provider)

    original = "¿Cómo me llamo?"

    plan = await planner.plan(original)

    assert plan.original_query == original
    assert plan.query == original
    assert plan.date_from is None
    assert plan.date_to is None


@pytest.mark.asyncio
async def test_invalid_json_structure():

    provider = FakeLLMProvider(
        response='["invalid"]'
    )

    planner = QueryPlanner(provider)

    plan = await planner.plan("Consulta original")

    assert plan.query == "Consulta original"


@pytest.mark.asyncio
async def test_empty_rewritten_query():

    planner = make_planner("   ")

    plan = await planner.plan("Consulta original")

    assert plan.query == "Consulta original"


@pytest.mark.asyncio
async def test_invalid_rewritten_query_type():

    planner = make_planner(123)

    plan = await planner.plan("Consulta original")

    assert plan.query == "Consulta original"


@pytest.mark.asyncio
async def test_invalid_temporal_expression_type():

    planner = make_planner(
        "consulta reformulada",
        123,
    )

    plan = await planner.plan("Consulta original")

    assert plan.temporal_expression is None
    assert plan.date_from is None
    assert plan.date_to is None


@pytest.mark.asyncio
async def test_empty_query_does_not_call_provider():

    provider = FakeLLMProvider()
    provider.chat = AsyncMock()

    planner = QueryPlanner(provider)

    plan = await planner.plan("")

    assert plan.query == ""

    provider.chat.assert_not_called()


@pytest.mark.asyncio
async def test_provider_failure_falls_back():

    provider = FakeLLMProvider()

    provider.chat = AsyncMock(
        side_effect=RuntimeError("Provider unavailable")
    )

    planner = QueryPlanner(provider)

    original = "¿Qué hice ayer?"

    plan = await planner.plan(original)

    assert plan.original_query == original
    assert plan.query == original
    assert plan.date_from is None
    assert plan.date_to is None

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "opening",
    ["```json", "```JSON", "```"],
)
async def test_planner_accepts_markdown_json(opening):

    from datetime import datetime
    from celeste.providers.fake import FakeLLMProvider

    response = (
        opening + "\n"
        '{"query": "actividades de ayer", '
        '"temporal_expression": "ayer"}\n'
        "```"
    )

    planner = QueryPlanner(
        FakeLLMProvider(response=response)
    )

    plan = await planner.plan(
        "Que hice ayer?",
        reference=datetime(2026, 12, 18, 12, 0),
    )

    assert plan.query == "actividades de ayer"
    assert plan.temporal_expression == "ayer"
    assert plan.date_from == "2026-12-17"
    assert plan.date_to == "2026-12-18"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        'Aqui tienes el resultado:\n{"query": "inventado"}',
        '```json\n{"query": "inventado"}',
        '```json\n{"query": "inventado"}\n```\nExplicacion',
    ],
)
async def test_planner_rejects_malformed_wrappers(
    response,
):

    from celeste.providers.fake import FakeLLMProvider

    planner = QueryPlanner(
        FakeLLMProvider(response=response)
    )

    plan = await planner.plan("Consulta original")

    assert plan.query == "Consulta original"
    assert plan.temporal_expression is None