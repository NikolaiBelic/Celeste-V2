import asyncio

from time import perf_counter

from celeste.core.assistant import Celeste
from celeste.providers import create_provider
from celeste.storage.database import Database
from celeste.storage.conversations import ConversationRepository
from celeste.storage.embeddings import EmbeddingRepository
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch
from celeste.memory.recall import MemoryRecall
from celeste.memory.indexer import MemoryIndexer


async def main():
    database = Database("data/celeste.db")
    database.initialize()

    repository = ConversationRepository(database)
    embedding_repository = EmbeddingRepository(database)

    embeddings = OllamaEmbeddingProvider()
    search = SemanticSearch(database)

    memory = MemoryRecall(embeddings, search)
    indexer = MemoryIndexer(embeddings, embedding_repository)

    provider = create_provider()

    celeste = Celeste(
        provider=provider,
        repository=repository,
        memory=memory,
        indexer=indexer,
    )

    print("=" * 60)
    print("CELESTE V3")
    print(f"Conversación: {celeste.conversation_id}")
    print("Comandos: /new, /exit")
    print("=" * 60)

    while True:
        message = input("\nTú: ").strip()

        if not message:
            continue

        if message == "/exit":
            break

        if message == "/new":
            celeste = Celeste(
                provider=provider,
                repository=repository,
                memory=memory,
                indexer=indexer,
            )

            print(
                f"\nNueva conversación: "
                f"{celeste.conversation_id}"
            )

            continue

        start = perf_counter()

        response = await celeste.respond(message)

        elapsed = perf_counter() - start

        print(f"\nCeleste: {response}")
        print(f"\n[{elapsed:.3f} s]")


if __name__ == "__main__":
    asyncio.run(main())