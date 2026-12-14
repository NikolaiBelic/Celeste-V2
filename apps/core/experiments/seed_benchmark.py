
import asyncio
import random

from pathlib import Path
from datetime import datetime, timedelta, timezone
from contextlib import closing
from time import perf_counter

from celeste.storage.database import Database
from celeste.storage.embeddings import EmbeddingRepository
from celeste.embeddings.ollama import OllamaEmbeddingProvider

from retrieval_dataset import EXPERIENCES, DISTRACTORS


TARGET_MESSAGES = 500
BATCH_SIZE = 32
RANDOM_SEED = 42

DATABASE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "benchmark.db"
)


def build_dataset():
    randomizer = random.Random(RANDOM_SEED)

    messages = list(EXPERIENCES)

    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 12, 12)

    total_days = (end_date - start_date).days

    while len(messages) < TARGET_MESSAGES:
        date = start_date + timedelta(
            days=randomizer.randint(0, total_days)
        )

        messages.append((
            date.strftime("%Y-%m-%d"),
            "user",
            randomizer.choice(DISTRACTORS),
        ))

    return sorted(
        messages,
        key=lambda message: message[0],
    )


def seed_messages(database):
    messages = build_dataset()

    with closing(database.connect()) as connection:

        existing = connection.execute(
            "SELECT COUNT(*) FROM messages"
        ).fetchone()[0]

        if existing:
            print(
                f"Base de datos ya inicializada: "
                f"{existing} mensajes."
            )
            return

        conversations = {}

        for index, (date, role, content) in enumerate(messages):

            timestamp = datetime.fromisoformat(
                date
            ).replace(
                hour=10,
                tzinfo=timezone.utc,
            ) + timedelta(seconds=index)

            created_at = timestamp.isoformat()

            if date not in conversations:

                cursor = connection.execute(
                    """
                    INSERT INTO conversations (created_at)
                    VALUES (?)
                    """,
                    (created_at,),
                )

                conversations[date] = cursor.lastrowid

            connection.execute(
                """
                INSERT INTO messages (
                    conversation_id,
                    role,
                    content,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    conversations[date],
                    role,
                    content,
                    created_at,
                ),
            )

        connection.commit()

    print(f"Mensajes almacenados: {len(messages)}")


async def seed_embeddings(database):

    provider = OllamaEmbeddingProvider()
    repository = EmbeddingRepository(database)

    with closing(database.connect()) as connection:
        rows = connection.execute(
            """
            SELECT m.id, m.content
            FROM messages m
            WHERE m.role = 'user'
              AND NOT EXISTS (
                  SELECT 1
                  FROM message_embeddings e
                  WHERE e.message_id = m.id
                    AND e.model = ?
              )
            ORDER BY m.id
            """,
            (provider.model,),
        ).fetchall()

    total = len(rows)

    print(f"Embeddings pendientes: {total}")

    start = perf_counter()

    for offset in range(0, total, BATCH_SIZE):

        batch = rows[offset:offset + BATCH_SIZE]

        vectors = await provider.embed([
            row["content"] for row in batch
        ])

        if len(vectors) != len(batch):
            raise RuntimeError(
                "Unexpected embedding count"
            )

        for row, vector in zip(batch, vectors):
            repository.save(
                row["id"],
                provider.model,
                vector,
            )

        completed = min(offset + BATCH_SIZE, total)

        print(
            f"Embeddings: {completed}/{total} "
            f"({completed / total * 100:.1f}%)"
        )

    print(
        f"Tiempo de indexacion: "
        f"{perf_counter() - start:.3f}s"
    )


async def main():

    print("CELESTE - Benchmark Dataset")
    print(f"Database: {DATABASE_PATH}")

    database = Database(DATABASE_PATH)
    database.initialize()

    seed_messages(database)

    await seed_embeddings(database)

    with closing(database.connect()) as connection:

        messages = connection.execute(
            "SELECT COUNT(*) FROM messages"
        ).fetchone()[0]

        embeddings = connection.execute(
            "SELECT COUNT(*) FROM message_embeddings"
        ).fetchone()[0]

        conversations = connection.execute(
            "SELECT COUNT(*) FROM conversations"
        ).fetchone()[0]

    print("\n--- RESULTADO ---")
    print(f"Conversaciones: {conversations}")
    print(f"Mensajes: {messages}")
    print(f"Embeddings: {embeddings}")
    print("\nBenchmark preparado.")


if __name__ == "__main__":
    asyncio.run(main())
