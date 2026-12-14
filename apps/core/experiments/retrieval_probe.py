
import asyncio

from time import perf_counter
from pathlib import Path

from celeste.storage.database import Database
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch
from celeste.memory.text_search import TextSearch
from celeste.memory.hybrid_search import HybridSearch


LIMIT = 5


def print_results(title, results, elapsed):
    print(f"\n--- {title} ({elapsed:.4f}s) ---")

    if not results:
        print("Sin resultados.")
        return

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. "
            f"[ID: {result['message_id']}] "
            f"[{result['role']}] "
            f"[Score: {result['score']:.6f}]"
        )

        print(f"   Fecha: {result['created_at']}")
        print(f"   {result['content']}")


async def main():
    database = Database(
        Path(__file__).resolve().parents[1]
        / "data"
        / "celeste.db"
    )

    database.initialize()

    embeddings = OllamaEmbeddingProvider()

    semantic_search = SemanticSearch(database)
    text_search = TextSearch(database)

    hybrid_search = HybridSearch(
        semantic_search,
        text_search,
    )

    print("CELESTE - Retrieval Probe")
    print("Escribe /exit para salir.")

    while True:
        query = input("\nConsulta: ").strip()

        if query == "/exit":
            break

        if not query:
            continue

        start = perf_counter()

        vectors = await embeddings.embed([query])
        vector = vectors[0]

        embedding_time = perf_counter() - start

        print(
            f"\nTiempo embedding: "
            f"{embedding_time:.4f}s"
        )

        start = perf_counter()

        semantic_results = semantic_search.search(
            vector,
            model=embeddings.model,
            limit=LIMIT,
        )

        print_results(
            "VECTORIAL",
            semantic_results,
            perf_counter() - start,
        )

        start = perf_counter()

        text_results = text_search.search(
            query,
            limit=LIMIT,
        )

        print_results(
            "TEXTUAL",
            text_results,
            perf_counter() - start,
        )

        start = perf_counter()

        hybrid_results = hybrid_search.search(
            query,
            vector,
            model=embeddings.model,
            limit=LIMIT,
        )

        print_results(
            "HIBRIDA",
            hybrid_results,
            perf_counter() - start,
        )


if __name__ == "__main__":
    asyncio.run(main())
