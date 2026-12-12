import asyncio

from contextlib import closing
from time import perf_counter

from celeste.storage.database import Database
from celeste.storage.embeddings import EmbeddingRepository
from celeste.embeddings.ollama import OllamaEmbeddingProvider


async def main():
    database = Database("data/celeste.db")
    database.initialize()

    repository = EmbeddingRepository(database)
    provider = OllamaEmbeddingProvider()

    with closing(database.connect()) as connection:
        messages = connection.execute(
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

    print(f"Mensajes pendientes: {len(messages)}")

    if not messages:
        print("No hay mensajes nuevos para indexar.")
        return

    start = perf_counter()

    texts = [message["content"] for message in messages]

    vectors = await provider.embed(texts)

    if len(vectors) != len(messages):
        raise RuntimeError("Unexpected number of embeddings")

    for message, vector in zip(messages, vectors):
        repository.save(
            message["id"],
            provider.model,
            vector,
        )

        print(
            f"Mensaje {message['id']} indexado "
            f"({len(vector)} dimensiones)"
        )

    print(f"Tiempo total: {perf_counter() - start:.3f} s")


if __name__ == "__main__":
    asyncio.run(main())