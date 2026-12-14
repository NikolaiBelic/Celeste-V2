
import asyncio

from pathlib import Path
from time import perf_counter

from celeste.storage.database import Database
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch


DATABASE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "benchmark.db"
)

LIMIT = 5

QUERIES = [
    (
        "¿Adónde fui de vacaciones en junio?",
        "2026-06-01",
        "2026-07-01",
        265,
    ),
    (
        "¿Qué visité el 24 de junio?",
        "2026-06-24",
        "2026-06-25",
        270,
    ),
    (
        "¿Dónde estaba el 26 de junio?",
        "2026-06-26",
        "2026-06-27",
        272,
    ),
    (
        "¿Qué libro estaba leyendo en febrero?",
        "2026-02-01",
        "2026-03-01",
        58,
    ),
    (
        "¿Cuánto teníamos ahorrado en mayo?",
        "2026-05-01",
        "2026-06-01",
        202,
    ),
]


def print_results(title, results, expected_id, elapsed):

    print(f"\n--- {title} ({elapsed * 1000:.2f} ms) ---")

    found_rank = None

    for rank, result in enumerate(results, start=1):

        correct = result["message_id"] == expected_id

        if correct:
            found_rank = rank

        marker = "[OK]" if correct else ""

        print(
            f"{rank}. [{result['message_id']}] "
            f"{marker} "
            f"Score: {result['score']:.4f}"
        )

        print(f"   Fecha: {result['created_at']}")
        print(f"   {result['content']}")

    if found_rank is None:
        print("Evidencia: NO ENCONTRADA")
    else:
        print(f"Evidencia: posicion {found_rank}")

    return found_rank


async def main():

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(DATABASE_PATH)

    database = Database(DATABASE_PATH)
    database.initialize()

    embeddings = OllamaEmbeddingProvider()
    search = SemanticSearch(database)

    global_hits = 0
    temporal_hits = 0

    print("CELESTE - Temporal Probe")

    for query, date_from, date_to, expected_id in QUERIES:

        print("\n" + "=" * 70)
        print(f"Consulta: {query}")
        print(f"Periodo: {date_from} / {date_to}")
        print(f"Evidencia esperada: {expected_id}")

        vector = (await embeddings.embed([query]))[0]

        start = perf_counter()

        global_results = search.search(
            vector,
            model=embeddings.model,
            limit=LIMIT,
        )

        global_rank = print_results(
            "GLOBAL",
            global_results,
            expected_id,
            perf_counter() - start,
        )

        start = perf_counter()

        temporal_results = search.search(
            vector,
            model=embeddings.model,
            limit=LIMIT,
            date_from=date_from,
            date_to=date_to,
        )

        temporal_rank = print_results(
            "TEMPORAL",
            temporal_results,
            expected_id,
            perf_counter() - start,
        )

        if global_rank is not None:
            global_hits += 1

        if temporal_rank is not None:
            temporal_hits += 1

    print("\n" + "=" * 70)
    print("RESULTADOS FINALES")
    print(f"Global Hit@5: {global_hits}/{len(QUERIES)}")
    print(f"Temporal Hit@5: {temporal_hits}/{len(QUERIES)}")


if __name__ == "__main__":
    asyncio.run(main())
