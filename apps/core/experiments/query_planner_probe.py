
import asyncio
import json

from datetime import datetime
from time import perf_counter

from celeste.providers import create_provider




SYSTEM_PROMPT = """
Tu tarea es preparar consultas para un sistema de memoria.

No respondas a la pregunta del usuario.

Devuelve exclusivamente un objeto JSON:

{
    "query": "consulta reformulada",
    "temporal_expression": null,
    "normalized_temporal_expression": null
}

Reglas:

- Conserva el significado original de la consulta.
- Conserva personas, entidades, negaciones y condiciones.
- No inventes información.
- Extrae literalmente la referencia temporal del usuario.
- Normaliza esa referencia para un analizador de fechas.
- Convierte los números escritos en letras a cifras.
- Elimina artículos innecesarios.
- No calcules fechas ni inventes años.
- Si una referencia es ambigua, no inventes una
  normalización concreta.
- No añadas explicaciones ni Markdown.

Ejemplos:

Usuario: ¿Dónde vivía hace tres años?
{
    "query": "lugar donde vivía hace tres años",
    "temporal_expression": "hace tres años",
    "normalized_temporal_expression": "hace 3 años"
}

Usuario: ¿Qué visité el 24 de junio?
{
    "query": "lugares que visité el 24 de junio",
    "temporal_expression": "el 24 de junio",
    "normalized_temporal_expression": "24 de junio"
}

Usuario: ¿Qué planes tengo para el año que viene?
{
    "query": "planes para el año que viene",
    "temporal_expression": "el año que viene",
    "normalized_temporal_expression": "el próximo año"
}

Usuario: ¿Qué hicimos aquel fin de semana?
{
    "query": "actividades que realizamos aquel fin de semana",
    "temporal_expression": "aquel fin de semana",
    "normalized_temporal_expression": null
}

Usuario: ¿Dónde trabaja actualmente Laura?
{
    "query": "lugar de trabajo actual de Laura",
    "temporal_expression": "actualmente",
    "normalized_temporal_expression": null
}

Usuario: ¿Cómo se llama mi perro?
{
    "query": "nombre de mi perro",
    "temporal_expression": null,
    "normalized_temporal_expression": null
}
"""




QUERIES = [
    "¿Cómo me llamo?",
    "¿A qué me dedico?",
    "¿Adónde fui de vacaciones en junio?",
    "¿Qué visité el 24 de junio?",
    "¿Dónde estaba el 26 de junio?",
    "¿Qué hice ayer?",
    "¿Qué hice la semana pasada?",
    "¿Qué libro estaba leyendo en febrero?",
    "¿Dónde trabaja actualmente Laura?",
    "¿Dónde trabajaba antes Laura?",
    "¿Dónde vivía hace tres años?",
    "¿Cuánto pesa actualmente mi perro?",
    "¿Qué hice el verano pasado?",
    "¿Cómo se llamaba mi expareja?",
    "¿Qué hicimos aquel fin de semana?",
    "¿Qué te conté anteayer?",
    "¿Te acuerdas de cuando fui al veterinario?",
    "¿He trabajado alguna vez en ciberseguridad?",
    "¿Cómo se llama mi gato?",
    "¿Qué planes tengo para el año que viene?",
]


async def main():

    provider = create_provider()

    today = datetime.now().date().isoformat()

    print("CELESTE - Query Planner Probe")
    print(f"Fecha actual: {today}")

    valid = 0

    start_total = perf_counter()

    for query in QUERIES:

        print("\n" + "=" * 70)
        print(f"Usuario: {query}")

        messages = [
            {
                "role": "system",
                "content": (
                    SYSTEM_PROMPT
                    + f"\nFecha actual: {today}"
                ),
            },
            {
                "role": "user",
                "content": query,
            },
        ]

        start = perf_counter()

        response = await provider.chat(messages)

        elapsed = perf_counter() - start

        try:

            plan = json.loads(response)

            print(
                json.dumps(
                    plan,
                    ensure_ascii=False,
                    indent=2,
                )
            )

            valid += 1

        except json.JSONDecodeError:

            print("JSON INVALIDO")
            print(response)

        print(f"Tiempo: {elapsed:.3f}s")

    print("\n" + "=" * 70)
    print("RESULTADOS FINALES")

    print(f"JSON validos: {valid}/{len(QUERIES)}")

    print(
        f"Tiempo total: "
        f"{perf_counter() - start_total:.3f}s"
    )


if __name__ == "__main__":
    asyncio.run(main())
