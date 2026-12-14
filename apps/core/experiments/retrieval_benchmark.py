
import asyncio

from pathlib import Path
from time import perf_counter

from celeste.storage.database import Database
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch
from celeste.memory.text_search import TextSearch
from celeste.memory.hybrid_search import HybridSearch

from retrieval_dataset import QUESTIONS


LIMIT = 5

DATABASE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "benchmark.db"
)


def find_answer_rank(results, evidence_ids):

    for rank, result in enumerate(results, start=1):

        if result["message_id"] in evidence_ids:
            return rank

    return None


def create_metrics():
    return {
        "queries": 0,
        "hit_at_1": 0,
        "hit_at_3": 0,
        "hit_at_5": 0,
        "reciprocal_rank": 0.0,
        "elapsed": 0.0,
    }


def update_metrics(metrics, rank, elapsed):
    metrics["queries"] += 1
    metrics["elapsed"] += elapsed

    if rank is None:
        return

    if rank <= 1:
        metrics["hit_at_1"] += 1

    if rank <= 3:
        metrics["hit_at_3"] += 1

    if rank <= 5:
        metrics["hit_at_5"] += 1

    metrics["reciprocal_rank"] += 1 / rank


def print_results(name, results, expected, evidence_ids, elapsed):

    rank = find_answer_rank(results, evidence_ids)

    print(f"\n{name} ({elapsed * 1000:.2f} ms)")

    if expected is None:
        print("Respuesta esperada: desconocida")

    elif rank is None:
        print("Coincidencia: NO ENCONTRADA")

    else:
        print(f"Coincidencia: posicion {rank}")

    for position, result in enumerate(results, start=1):

        print(
            f"  {position}. "
            f"[{result['message_id']}] "
            f"[{result['role']}] "
            f"{result['content']}"
        )

    return rank


def print_metrics(name, metrics):

    total = metrics["queries"]

    print(f"\n--- {name} ---")

    if total == 0:
        return

    for key, label in [
        ("hit_at_1", "Hit@1"),
        ("hit_at_3", "Hit@3"),
        ("hit_at_5", "Hit@5"),
    ]:
        hits = metrics[key]

        print(
            f"{label}: {hits}/{total} "
            f"({hits / total * 100:.2f}%)"
        )

    mrr = metrics["reciprocal_rank"] / total

    print(f"MRR: {mrr:.4f}")

    average_time = (
        metrics["elapsed"] / total * 1000
    )

    print(f"Tiempo medio: {average_time:.3f} ms")


async def main():

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(DATABASE_PATH)

    database = Database(DATABASE_PATH)
    database.initialize()

    embeddings = OllamaEmbeddingProvider()

    semantic = SemanticSearch(database)
    text = TextSearch(database)

    hybrid = HybridSearch(
        semantic,
        text,
    )

    metrics = {
        "VECTORIAL": create_metrics(),
        "TEXTUAL": create_metrics(),
        "HIBRIDA": create_metrics(),
    }

    print("CELESTE - Retrieval Benchmark")
    print(f"Preguntas: {len(QUESTIONS)}")
    print(f"Resultados por consulta: {LIMIT}")

    start_total = perf_counter()

    for index, (question, expected, evidence_ids) in enumerate(
        QUESTIONS, start=1
    ):

        print("\n" + "=" * 70)
        print(f"[{index}/{len(QUESTIONS)}] {question}")
        print(f"Esperado: {expected}")

        vector = (
            await embeddings.embed([question])
        )[0]

        searches = {
            "VECTORIAL": lambda: semantic.search(
                vector,
                model=embeddings.model,
                limit=LIMIT,
            ),
            "TEXTUAL": lambda: text.search(
                question,
                limit=LIMIT,
            ),
            "HIBRIDA": lambda: hybrid.search(
                question,
                vector,
                model=embeddings.model,
                limit=LIMIT,
            ),
        }

        for name, search in searches.items():

            start = perf_counter()

            results = search()

            elapsed = perf_counter() - start

            rank = print_results(
                name,
                results,
                expected,
                evidence_ids,
                elapsed,
            )

            if expected is not None:

                update_metrics(
                    metrics[name],
                    rank,
                    elapsed,
                )

    print("\n" + "=" * 70)
    print("RESULTADOS FINALES")
    print("=" * 70)

    for name, values in metrics.items():
        print_metrics(name, values)

    print(
        f"\nTiempo total: "
        f"{perf_counter() - start_total:.3f}s"
    )


if __name__ == "__main__":
    asyncio.run(main())
