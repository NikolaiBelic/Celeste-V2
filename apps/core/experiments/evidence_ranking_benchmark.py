
import asyncio

from time import perf_counter

from celeste.storage.database import Database
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch
from celeste.memory.diversity import diversify_results

from retrieval_dataset import QUESTIONS

from retrieval_benchmark import (
    DATABASE_PATH,
    LIMIT,
    create_metrics,
    update_metrics,
    find_answer_rank,
    print_metrics,
)


CANDIDATE_LIMIT = 50

FACTORS = [
    1.0,
    0.9,
    0.8,
    0.7,
    0.6,
    0.5,
]


def rank_candidates(candidates, factor):

    ranked = []

    for candidate in candidates:

        content = candidate["content"].strip()

        is_question = (
            content.startswith("¿")
            and content.endswith("?")
        )

        adjusted_score = candidate["score"]

        if is_question:
            adjusted_score *= factor

        ranked.append({
            **candidate,
            "adjusted_score": adjusted_score,
        })

    ranked.sort(
        key=lambda result: result["adjusted_score"],
        reverse=True,
    )

    return diversify_results(
        ranked,
        limit=LIMIT,
    )


async def main():

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(DATABASE_PATH)

    database = Database(DATABASE_PATH)
    database.initialize()

    embeddings = OllamaEmbeddingProvider()
    semantic = SemanticSearch(database)

    metrics = {
        factor: create_metrics()
        for factor in FACTORS
    }

    print("CELESTE - Evidence Ranking Benchmark")
    print(f"Preguntas: {len(QUESTIONS)}")
    print(f"Candidatos: {CANDIDATE_LIMIT}")
    print(f"Resultados: {LIMIT}")
    print(f"Factores: {FACTORS}")

    start_total = perf_counter()

    for index, (question, expected, evidence_ids) in enumerate(
        QUESTIONS,
        start=1,
    ):

        print("\n" + "=" * 70)
        print(f"[{index}/{len(QUESTIONS)}] {question}")
        print(f"Esperado: {expected}")

        vector = (
            await embeddings.embed([question])
        )[0]

        start_search = perf_counter()

        candidates = semantic.search(
            vector,
            model=embeddings.model,
            limit=CANDIDATE_LIMIT,
        )

        search_elapsed = perf_counter() - start_search

        baseline_rank = None

        for factor in FACTORS:

            start = perf_counter()

            results = rank_candidates(
                candidates,
                factor,
            )

            elapsed = (
                search_elapsed
                + perf_counter()
                - start
            )

            rank = find_answer_rank(
                results,
                evidence_ids,
            )

            if factor == 1.0:
                baseline_rank = rank

            if expected is not None:

                update_metrics(
                    metrics[factor],
                    rank,
                    elapsed,
                )

            if expected is None:

                status = "UNKNOWN"

            elif rank is None:

                status = "MISS"

            else:

                status = f"Rank {rank}"

            if expected is not None and factor != 1.0:

                if baseline_rank is None and rank is not None:

                    status += " | RECOVERED"

                elif baseline_rank is not None and rank is None:

                    status += " | LOST"

                elif rank is not None and baseline_rank is not None:

                    if rank < baseline_rank:
                        status += " | IMPROVED"

                    elif rank > baseline_rank:
                        status += " | WORSE"

            print(
                f"Factor {factor:.1f}: "
                f"{status}"
            )

    print("\n" + "=" * 70)
    print("RESULTADOS FINALES")
    print("=" * 70)

    for factor, values in metrics.items():

        print_metrics(
            f"FACTOR {factor:.1f}",
            values,
        )

    print(
        f"\nTiempo total: "
        f"{perf_counter() - start_total:.3f}s"
    )


if __name__ == "__main__":
    asyncio.run(main())
