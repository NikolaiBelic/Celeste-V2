
import asyncio

from pathlib import Path
from time import perf_counter

from celeste.storage.database import Database
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch
from celeste.memory.diversity import diversify_results
from celeste.memory.retriever import MemoryRetriever

from retrieval_dataset import QUESTIONS


DATABASE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "benchmark.db"
)

LIMIT = 5
CANDIDATE_LIMIT = 50

TEMPORAL_RANGES = {
    "¿Adónde fui de vacaciones en junio?": (
        "2026-06-01", "2026-07-01"
    ),
    "¿Qué visité el 24 de junio?": (
        "2026-06-24", "2026-06-25"
    ),
    "¿Dónde estaba el 26 de junio?": (
        "2026-06-26", "2026-06-27"
    ),
    "¿Qué libro estaba leyendo en febrero?": (
        "2026-02-01", "2026-03-01"
    ),
    "¿Cuánto teníamos ahorrado en mayo?": (
        "2026-05-01", "2026-06-01"
    ),
}

def find_rank(results, evidence_ids):

    for rank, result in enumerate(results, start=1):

        if result["message_id"] in evidence_ids:
            return rank

    return None


async def main():

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(DATABASE_PATH)

    database = Database(DATABASE_PATH)
    database.initialize()

    embeddings = OllamaEmbeddingProvider()
    search = SemanticSearch(database)
    retriever = MemoryRetriever(search)

    total = 0

    hits = {
        "original": 0,
        "diverse": 0,
        "combined": 0,
    }

    mrr = {
        name: 0.0
        for name in hits
    }

    print("CELESTE - Combined Retrieval Probe")

    start = perf_counter()

    for question, expected, evidence_ids in QUESTIONS:

        if not evidence_ids:
            continue

        total += 1

        vector = (
            await embeddings.embed([question])
        )[0]

        candidates = search.search(
            vector,
            model=embeddings.model,
            limit=CANDIDATE_LIMIT,
        )

        original = candidates[:LIMIT]

        diverse = diversify_results(
            candidates,
            limit=LIMIT,
        )

        date_range = TEMPORAL_RANGES.get(question)

        date_from, date_to = date_range or (None, None)

        combined = retriever.retrieve(
            vector,
            model=embeddings.model,
            limit=LIMIT,
            date_from=date_from,
            date_to=date_to,
        )

        results = {
            "original": original,
            "diverse": diverse,
            "combined": combined,
        }

        print("\n" + "=" * 70)
        print(f"Consulta: {question}")
        print(f"Esperado: {expected}")
        print(f"Periodo: {date_range}")

        for name, items in results.items():

            rank = find_rank(
                items,
                evidence_ids,
            )

            if rank is not None:
                hits[name] += 1
                mrr[name] += 1 / rank

            print(f"{name}: {rank}")

        print("\nRecuerdos seleccionados:")

        for position, result in enumerate(
            combined,
            start=1,
        ):

            marker = (
                "[OK]"
                if result["message_id"] in evidence_ids
                else ""
            )

            print(
                f"{position}. "
                f"[{result['message_id']}] "
                f"{marker} "
                f"{result['content']}"
            )

    print("\n" + "=" * 70)
    print("RESULTADOS FINALES")

    for name in hits:

        print(
            f"{name}: "
            f"{hits[name]}/{total} "
            f"({hits[name] / total * 100:.2f}%)"
        )

        print(f"MRR: {mrr[name] / total:.4f}")

    print(
        f"\nTiempo total: "
        f"{perf_counter() - start:.3f}s"
    )


if __name__ == "__main__":
    asyncio.run(main())
