import random
import struct

from contextlib import closing
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository
from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.text_search import TextSearch
from celeste.memory.episodic.hybrid_search import HybridSearch


DIMENSIONS = 1024
MODEL = "benchmark-model"
NOW = "2026-12-18T10:00:00+00:00"
SIZES = (1_000, 10_000, 50_000)
REPETITIONS = 5


def create_vector_bank():

    rng = random.Random(42)

    return [
        struct.pack(
            f"<{DIMENSIONS}f",
            *[
                rng.uniform(-1.0, 1.0)
                for _ in range(DIMENSIONS)
            ],
        )
        for _ in range(128)
    ]


def create_content(message_id):

    if message_id % 20 == 1:

        return (
            f"Kenya ha visitado al veterinario. "
            f"Registro {message_id}"
        )

    if message_id % 7 == 0:

        return (
            f"Estoy aprendiendo programacion y "
            f"ciberseguridad. Registro {message_id}"
        )

    return (
        f"Hoy he realizado diferentes actividades. "
        f"Registro {message_id}"
    )


def seed_database(database, count, vector_bank):

    start = perf_counter()

    with closing(database.connect()) as connection:

        with connection:

            connection.executemany(
                """
                INSERT INTO episodic_messages (
                    id,
                    role,
                    content,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    (
                        message_id,
                        "user" if message_id % 2 else "assistant",
                        create_content(message_id),
                        NOW,
                    )
                    for message_id in range(1, count + 1)
                ),
            )

            connection.executemany(
                """
                INSERT INTO episodic_embeddings (
                    episodic_messages_id,
                    model,
                    dimensions,
                    vector,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    (
                        message_id,
                        MODEL,
                        DIMENSIONS,
                        vector_bank[
                            message_id % len(vector_bank)
                        ],
                        NOW,
                    )
                    for message_id in range(1, count + 1, 2)
                ),
            )

    return perf_counter() - start


def measure(operation, repetitions=REPETITIONS):

    # Calentamiento.
    operation()

    samples = []

    for _ in range(repetitions):

        start = perf_counter()

        results = operation()

        samples.append(
            (perf_counter() - start) * 1000
        )

        assert results

    return {
        "median_ms": median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def measure_write(database, vector):

    repository = EpisodicRepository(database)
    embeddings = EmbeddingRepository(database)

    samples = []

    for index in range(20):

        start = perf_counter()

        message_id = repository.add_message(
            "user",
            f"New benchmark message {index}",
        )

        embeddings.save(
            message_id,
            MODEL,
            vector,
        )

        samples.append(
            (perf_counter() - start) * 1000
        )

    return {
        "median_ms": median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def print_metrics(label, metrics):

    print(
        f"{label:20} | "
        f"Median: {metrics['median_ms']:10.3f} ms | "
        f"Min: {metrics['min_ms']:10.3f} ms | "
        f"Max: {metrics['max_ms']:10.3f} ms"
    )


def run_benchmark(count, vector_bank):

    with TemporaryDirectory() as directory:

        database = MemoryDatabase(
            Path(directory) / "benchmark.db",
            str(uuid4()),
        )

        database.create()

        seed_time = seed_database(
            database,
            count,
            vector_bank,
        )

        query = "Kenya veterinario"

        vector = list(
            struct.unpack(
                f"<{DIMENSIONS}f",
                vector_bank[1],
            )
        )

        text_search = TextSearch(database)

        vector_search = VectorSearch(database)

        hybrid_search = HybridSearch(
            vector_search,
            text_search,
        )

        size_mb = (
            database.path.stat().st_size
            / (1024 * 1024)
        )

        print("\n" + "=" * 95)
        print(f"Messages: {count:,}")
        print(f"Embeddings: {count // 2:,}")
        print(f"Dimensions: {DIMENSIONS}")
        print(f"Database size: {size_mb:.2f} MiB")
        print(f"Bulk initialization: {seed_time:.3f} s")
        print("=" * 95, flush=True)

        print_metrics(
            "Text search",
            measure(
                lambda: text_search.search(
                    query,
                    limit=5,
                )
            ),
        )

        print_metrics(
            "Vector search",
            measure(
                lambda: vector_search.search(
                    vector,
                    model=MODEL,
                    limit=5,
                )
            ),
        )

        print_metrics(
            "Hybrid search",
            measure(
                lambda: hybrid_search.search(
                    query,
                    vector,
                    model=MODEL,
                    limit=5,
                )
            ),
        )

        print_metrics(
            "Message + embedding",
            measure_write(
                database,
                vector,
            ),
        )


def main():

    vector_bank = create_vector_bank()

    print("CELESTE V3 - EPISODIC MEMORY BENCHMARK")
    print("Synthetic dataset")
    print("No LLM or embedding inference")

    for count in SIZES:

        run_benchmark(
            count,
            vector_bank,
        )

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()