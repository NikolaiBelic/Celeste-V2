import asyncio

from time import perf_counter

from celeste.storage.database import Database
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch


async def main():
    database = Database("data/celeste.db")
    database.initialize()

    provider = OllamaEmbeddingProvider()
    search = SemanticSearch(database)

    print("Buscador semántico de Celeste")
    print("Escribe 'salir' para terminar.\n")

    while True:
        query = input("Consulta: ").strip()

        if query.lower() == "salir":
            break

        if not query:
            continue

        start = perf_counter()

        vectors = await provider.embed([query])

        embedding_time = perf_counter() - start

        start = perf_counter()

        results = search.search(
            vectors[0],
            model=provider.model,
            limit=3,
        )

        search_time = perf_counter() - start

        print("\n" + "=" * 70)

        for result in results:
            print(f"Similitud: {result['score']:.4f}")
            print(f"Mensaje: {result['message_id']}")
            print(f"Conversación: {result['conversation_id']}")
            print(f"Fecha: {result['created_at']}")
            print(f"Contenido: {result['content']}")
            print("-" * 70)

        print(f"Embedding: {embedding_time:.4f} s")
        print(f"Búsqueda: {search_time:.4f} s")
        print(f"Total: {embedding_time + search_time:.4f} s")
        print()


if __name__ == "__main__":
    asyncio.run(main())