import asyncio

from celeste.storage.database import Database
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch
from celeste.memory.diversity import diversify_results


QUERIES = [
    "¿Cómo se llama mi perro?",
    "¿Qué me dijo el veterinario?",
    "¿Cómo me llamo?",
    "¿Cuál es mi videojuego favorito?",
    "¿Qué hermana mía quiere cambiar de trabajo?",
    "¿Cuál es mi restaurante favorito?",
]


def penalize_questions(results):

    adjusted = []

    for result in results:

        content = result["content"].strip()

        is_question = (
            content.startswith("¿")
            and content.endswith("?")
        )

        adjusted_score = result["score"]

        if is_question:
            adjusted_score *= 0.7

        adjusted.append({
            **result,
            "adjusted_score": adjusted_score,
        })

    return sorted(
        adjusted,
        key=lambda result: result["adjusted_score"],
        reverse=True,
    )


def print_results(label, results):

    print(f"\n--- {label} ---")

    for rank, result in enumerate(results, start=1):

        score = result["score"]

        adjusted = result.get(
            "adjusted_score",
            score,
        )

        print(
            f"{rank}. [{result['message_id']}] "
            f"Score: {score:.4f} | "
            f"Adjusted: {adjusted:.4f}"
        )

        print(f"   {result['content']}")


async def main():

    database = Database("data/celeste.db")
    database.initialize()

    embeddings = OllamaEmbeddingProvider()
    search = SemanticSearch(database)

    print("CELESTE - Evidence Ranking Probe")

    for query in QUERIES:

        print("\n" + "=" * 70)
        print(f"Consulta: {query}")

        vector = (
            await embeddings.embed([query])
        )[0]

        candidates = search.search(
            vector,
            model=embeddings.model,
            limit=50,
        )

        original = candidates[:5]

        diverse = diversify_results(
            candidates,
            limit=5,
        )

        penalized = penalize_questions(
            candidates
        )

        penalized = diversify_results(
            penalized,
            limit=5,
        )

        print_results("ORIGINAL", original)

        print_results("DIVERSE", diverse)

        print_results("PENALIZED", penalized)


if __name__ == "__main__":
    asyncio.run(main())