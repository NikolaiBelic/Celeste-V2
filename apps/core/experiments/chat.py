
import asyncio
import logging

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
from celeste.memory.planner import QueryPlanner
from celeste.memory.retriever import MemoryRetriever
from celeste.memory.context_expander import ContextExpander
from celeste.memory.context_selector import ContextSelector


async def main():
    logging.basicConfig(
        level=logging.WARNING,
        format="%(message)s",
    )

    logging.getLogger(
        "celeste.core.assistant"
    ).setLevel(logging.DEBUG)

    database = Database("data/celeste.db")
    database.initialize()

    repository = ConversationRepository(database)
    embedding_repository = EmbeddingRepository(database)

    provider = create_provider()

    embeddings = OllamaEmbeddingProvider()
    search = SemanticSearch(database)

    planner = QueryPlanner(provider)
    retriever = MemoryRetriever(search)

    context_expander = ContextExpander(
        repository,
        before=2,
        after=2,
    )

    context_selector = ContextSelector(
        context_limit=10,
    )

    memory = MemoryRecall(
        embeddings,
        search,
        planner=planner,
        retriever=retriever,
        context_expander=context_expander,
        context_selector=context_selector,
    )

    indexer = MemoryIndexer(
        embeddings,
        embedding_repository,
    )

    celeste = Celeste(
        provider=provider,
        repository=repository,
        memory=memory,
        indexer=indexer,
        memory_limit=5,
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
                memory_limit=5,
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
