
import asyncio
import sqlite3

from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing

from celeste.storage.database import Database
from celeste.storage.embeddings import EmbeddingRepository
from celeste.embeddings.ollama import OllamaEmbeddingProvider
from celeste.embeddings.search import SemanticSearch
from celeste.memory.retriever import MemoryRetriever


SOURCE_DATABASE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "benchmark.db"
)


EXPERIENCES = [
    (
        "2026-08-15T10:00:00+00:00",
        "En junio estuve de vacaciones en Asturias.",
    ),
    (
        "2026-09-10T10:00:00+00:00",
        "El 25 de junio visité Cudillero.",
    ),
]


QUERIES = [
    (
        "¿Adónde fui de vacaciones en junio?",
        "2026-06-01",
        "2026-07-01",
        0,
    ),
    (
        "¿Qué visité el 25 de junio?",
        "2026-06-25",
        "2026-06-26",
        1,
    ),
]


async def add_experiences(database, embeddings):

    repository = EmbeddingRepository(database)
    message_ids = []

    for created_at, content in EXPERIENCES:

        with closing(database.connect()) as connection:

            cursor = connection.execute(
                """
                INSERT INTO conversations (created_at)
                VALUES (?)
                """,
                (created_at,),
            )

            conversation_id = cursor.lastrowid

            cursor = connection.execute(
                """
                INSERT INTO messages (
                    conversation_id,
                    role,
                    content,
                    created_at
                )
                VALUES (?, 'user', ?, ?)
                """,
                (
                    conversation_id,
                    content,
                    created_at,
                ),
            )

            message_id = cursor.lastrowid

            connection.commit()

        vector = (
            await embeddings.embed([content])
        )[0]

        repository.save(
            message_id,
            embeddings.model,
            vector,
        )

        message_ids.append(message_id)

    return message_ids


def print_results(title, results, expected_id):

    print(f"\n--- {title} ---")

    found = False

    for rank, result in enumerate(results, start=1):

        correct = result["message_id"] == expected_id
        marker = "[OK]" if correct else ""

        if correct:
            found = True

        print(
            f"{rank}. [{result['message_id']}] "
            f"{marker} "
            f"Score: {result['score']:.4f}"
        )

        print(f"   Fecha: {result['created_at']}")
        print(f"   {result['content']}")

    print(f"Evidencia posterior encontrada: {found}")

    return found


async def main():

    if not SOURCE_DATABASE.exists():
        raise FileNotFoundError(SOURCE_DATABASE)

    with TemporaryDirectory() as directory:

        target = Path(directory) / "late_memory.db"

        with closing(
            sqlite3.connect(SOURCE_DATABASE)
        ) as source:

            with closing(
                sqlite3.connect(target)
            ) as destination:

                source.backup(destination)

        database = Database(target)
        database.initialize()

        embeddings = OllamaEmbeddingProvider()
        search = SemanticSearch(database)
        retriever = MemoryRetriever(search)

        message_ids = await add_experiences(
            database,
            embeddings,
        )

        print("CELESTE - Late Memory Probe")

        for query, date_from, date_to, index in QUERIES:

            expected_id = message_ids[index]

            print("\n" + "=" * 70)
            print(f"Consulta: {query}")
            print(f"Evidencia posterior: {expected_id}")

            vector = (
                await embeddings.embed([query])
            )[0]

            global_results = search.search(
                vector,
                model=embeddings.model,
                limit=5,
            )

            temporal_results = search.search(
                vector,
                model=embeddings.model,
                limit=5,
                date_from=date_from,
                date_to=date_to,
            )

            combined_results = retriever.retrieve(
                vector,
                model=embeddings.model,
                limit=5,
                date_from=date_from,
                date_to=date_to,
            )

            print_results(
                "GLOBAL",
                global_results,
                expected_id,
            )

            print_results(
                "TEMPORAL",
                temporal_results,
                expected_id,
            )

            print_results(
                "COMBINADA",
                combined_results,
                expected_id,
            )


if __name__ == "__main__":
    asyncio.run(main())