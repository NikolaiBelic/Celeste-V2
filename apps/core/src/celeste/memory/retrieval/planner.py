from celeste.diagnostics.inference import inference_scope


import json
import logging

from dataclasses import dataclass, asdict

from celeste.diagnostics.context import emit_trace
from datetime import datetime

from celeste.providers import LLMProvider
from celeste.memory.retrieval.temporal import TemporalResolver


logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """
Tu tarea es preparar consultas para un sistema de memoria.

No respondas a la pregunta del usuario.

Devuelve exclusivamente un objeto JSON:

{
    "query": "consulta reformulada",
    "temporal_expression": null
}

Reglas:

- Reformula la consulta conservando su significado.
- Conserva personas, entidades, negaciones y condiciones.
- No inventes información.
- Extrae literalmente la referencia temporal del mensaje.
- No calcules fechas.
- Si no existe una referencia temporal, devuelve null.
- No añadas explicaciones ni Markdown.

Ejemplos:

Usuario: ¿Qué hice anteayer?
{
    "query": "actividades que realicé anteayer",
    "temporal_expression": "anteayer"
}

Usuario: ¿Dónde estaba el 26 de junio?
{
    "query": "lugar donde estaba el 26 de junio",
    "temporal_expression": "26 de junio"
}

Usuario: ¿Cómo se llama mi perro?
{
    "query": "nombre de mi perro",
    "temporal_expression": null
}
"""


def parse_plan_response(response: str) -> dict:

    response = response.strip()

    lines = response.splitlines()

    if (
        len(lines) >= 3
        and lines[0].strip().casefold() in ("```json", "```")
        and lines[-1].strip() == "```"
    ):

        response = "\n".join(lines[1:-1])

    data = json.loads(response)

    if not isinstance(data, dict):

        raise ValueError(
            "Query plan must be a JSON object"
        )

    return data


@dataclass(frozen=True)
class QueryPlan:

    original_query: str
    query: str
    temporal_expression: str | None = None
    date_from: str | None = None
    date_to: str | None = None


class QueryPlanner:

    def __init__(
        self,
        provider: LLMProvider,
        temporal_resolver: TemporalResolver | None = None,
    ) -> None:

        self.provider = provider

        self.temporal_resolver = (
            temporal_resolver or TemporalResolver()
        )

    async def plan(
        self,
        query: str,
        reference: datetime | None = None,
    ) -> QueryPlan:

        fallback = QueryPlan(
            original_query=query,
            query=query,
        )

        if not query.strip():

            emit_trace(
                "retrieval.plan.fallback",
                {
                    "reason": "empty_query",
                    "plan": asdict(fallback),
                },
            )

            return fallback

        emit_trace(
            "retrieval.plan.started",
            {
                "query": query,
                "reference": (
                    reference.isoformat()
                    if reference is not None
                    else None
                ),
            },
        )

        try:

            with inference_scope("query_planning"):
                response = await self.provider.chat([
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": query,
                    },
                ])

            data = parse_plan_response(response)

            rewritten = data.get("query")

            if not isinstance(rewritten, str):
                rewritten = query

            rewritten = rewritten.strip() or query

            temporal_expression = data.get(
                "temporal_expression"
            )

            if not isinstance(temporal_expression, str):
                temporal_expression = None

            if temporal_expression:

                temporal_expression = (
                    temporal_expression.strip()
                )

                if (
                    not temporal_expression
                    or temporal_expression.casefold()
                    not in query.casefold()
                ):
                    temporal_expression = None

            dates = self.temporal_resolver.resolve(
                temporal_expression,
                reference,
            )

            date_from, date_to = dates or (None, None)

            plan = QueryPlan(
                original_query=query,
                query=rewritten,
                temporal_expression=temporal_expression,
                date_from=date_from,
                date_to=date_to,
            )

            emit_trace(
                "retrieval.plan.completed",
                {
                    "plan": asdict(plan),
                },
            )

            return plan

        except Exception as error:

            emit_trace(
                "retrieval.plan.fallback",
                {
                    "reason": "planning_failed",
                    "error_type": type(error).__name__,
                    "plan": asdict(fallback),
                },
            )

            logger.exception("Query planning failed")

            return fallback
