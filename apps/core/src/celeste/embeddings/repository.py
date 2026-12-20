import struct

from contextlib import closing
from datetime import datetime, timezone
from enum import Enum

from celeste.memory.database import MemoryDatabase

from celeste.diagnostics.context import get_user_trace


class EmbeddingSource(Enum):

    EPISODIC = (
        "episodic_messages",
        "episodic_embeddings",
        "episodic_messages_id",
        "Message not found",
    )

    SEMANTIC = (
        "semantic_observations",
        "semantic_embeddings",
        "semantic_observations_id",
        "Observation not found",
    )


class EmbeddingRepositoryBase:

    def __init__(
        self,
        database: MemoryDatabase,
        source: EmbeddingSource,
    ) -> None:

        if not isinstance(source, EmbeddingSource):
            raise ValueError(
                "Invalid embedding source"
            )

        self.database = database
        self._source = source

        (
            source_table,
            embedding_table,
            foreign_key,
            self._not_found_message,
        ) = source.value

        self._save_sql = f"""
            INSERT INTO {embedding_table} (
                {foreign_key},
                model,
                dimensions,
                vector,
                created_at
            )
            SELECT
                id,
                ?,
                ?,
                ?,
                ?
            FROM {source_table}
            WHERE id = ?
            ON CONFLICT({foreign_key}, model)
            DO UPDATE SET
                dimensions = excluded.dimensions,
                vector = excluded.vector,
                created_at = excluded.created_at
        """

        self._get_sql = f"""
            SELECT
                dimensions,
                vector
            FROM {embedding_table}
            WHERE {foreign_key} = ?
              AND model = ?
        """

    def _save(
        self,
        entity_id: int,
        model: str,
        vector: list[float],
    ) -> None:

        if not vector:
            raise ValueError(
                "Embedding cannot be empty"
            )

        dimensions = len(vector)

        binary_vector = struct.pack(
            f"<{dimensions}f",
            *vector,
        )

        created_at = datetime.now(
            timezone.utc
        ).isoformat()

        with closing(self.database.connect()) as connection:

            with connection:

                cursor = connection.execute(
                    self._save_sql,
                    (
                        model,
                        dimensions,
                        binary_vector,
                        created_at,
                        entity_id,
                    ),
                )

                if cursor.rowcount == 0:

                    raise ValueError(
                        self._not_found_message
                    )

        trace = get_user_trace(
            self.database.user_id
        )

        if trace is not None:

            trace.emit(
                "embeddings.persistence.completed",
                {
                    "source": self._source.name.lower(),
                    "entity_id": entity_id,
                    "model": model,
                    "dimensions": dimensions,
                    "storage_type": "float32",
                    "storage_bytes": len(binary_vector),
                    "vector": list(
                        struct.unpack(
                            f"<{dimensions}f",
                            binary_vector,
                        )
                    ),
                    "created_at": created_at,
                },
            )

    def _get(
        self,
        entity_id: int,
        model: str,
    ) -> list[float] | None:

        with closing(self.database.connect()) as connection:

            row = connection.execute(
                self._get_sql,
                (
                    entity_id,
                    model,
                ),
            ).fetchone()

        if row is None:
            return None

        return list(
            struct.unpack(
                f"<{row['dimensions']}f",
                row["vector"],
            )
        )