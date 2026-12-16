
import asyncio
import logging

from time import perf_counter

from celeste.core.assistant import Celeste
from celeste.providers import create_provider
from celeste.config import load_settings
from celeste.storage.database import Database
from celeste.memory.episodic.repository import ConversationRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.memory.episodic.vector_search import SemanticSearch
from celeste.memory.episodic.recall import MemoryRecall
from celeste.memory.episodic.indexer import MemoryIndexer
from celeste.memory.retrieval.planner import QueryPlanner
from celeste.memory.episodic.retriever import MemoryRetriever
from celeste.memory.episodic.context_expander import ContextExpander
from celeste.memory.episodic.context_selector import ContextSelector


async def main():
    settings = load_settings()

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    logging.getLogger("celeste").setLevel(
        settings.log_level
    )

    database = Database(settings.database_path)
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
    print(f"Entorno: {settings.environment.upper()}")
    print(f"Base de datos: {settings.database_path}")
    print(f"Nivel de logging: {settings.log_level}")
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
