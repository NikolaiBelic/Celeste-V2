
import asyncio

from pathlib import Path
from time import perf_counter

from celeste.storage.database import Database
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch

from retrieval_dataset import QUESTIONS


DATABASE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "benchmark.db"
)

LIMIT = 5
CANDIDATE_LIMIT = 50


def diversify(results, limit):

    selected = []
    seen = set()

    for result in results:

        content = result["content"].strip().casefold()

        key = (result["role"], content)

        if key in seen:
            continue

        seen.add(key)
        selected.append(result)

        if len(selected) >= limit:
            break

    return selected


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

    baseline_hits = 0
    diverse_hits = 0

    baseline_mrr = 0.0
    diverse_mrr = 0.0

    total = 0

    print("CELESTE - Diversity Probe")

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

        baseline = candidates[:LIMIT]

        diverse = diversify(
            candidates,
            LIMIT,
        )

        baseline_rank = find_rank(
            baseline,
            evidence_ids,
        )

        diverse_rank = find_rank(
            diverse,
            evidence_ids,
        )

        if baseline_rank is not None:
            baseline_hits += 1
            baseline_mrr += 1 / baseline_rank

        if diverse_rank is not None:
            diverse_hits += 1
            diverse_mrr += 1 / diverse_rank

        print("\n" + "=" * 70)
        print(f"Consulta: {question}")
        print(f"Esperado: {expected}")

        print(f"\nOriginal: {baseline_rank}")
        print(f"Diversificada: {diverse_rank}")

        for rank, result in enumerate(diverse, start=1):

            marker = (
                "[OK]"
                if result["message_id"] in evidence_ids
                else ""
            )

            print(
                f"{rank}. [{result['message_id']}] "
                f"{marker} {result['content']}"
            )

    print("\n" + "=" * 70)
    print("RESULTADOS FINALES")

    print(
        f"Original Hit@5: "
        f"{baseline_hits}/{total} "
        f"({baseline_hits / total * 100:.2f}%)"
    )

    print(
        f"Diversificada Hit@5: "
        f"{diverse_hits}/{total} "
        f"({diverse_hits / total * 100:.2f}%)"
    )

    print(
        f"Original MRR: "
        f"{baseline_mrr / total:.4f}"
    )

    print(
        f"Diversificada MRR: "
        f"{diverse_mrr / total:.4f}"
    )

    print(
        f"Tiempo total: "
        f"{perf_counter() - start:.3f}s"
    )


if __name__ == "__main__":
    asyncio.run(main())
