import struct

from contextlib import closing
from datetime import datetime, timezone

from celeste.storage.database import Database


class EmbeddingRepository:

    def __init__(self, database: Database) -> None:
        self.database = database

    def save(
        self,
        message_id: int,
        model: str,
        vector: list[float],
    ) -> None:

        if not vector:
            raise ValueError("Embedding cannot be empty")

        dimensions = len(vector)

        binary_vector = struct.pack(
            f"<{dimensions}f",
            *vector,
        )

        created_at = datetime.now(timezone.utc).isoformat()

        with closing(self.database.connect()) as connection:
            connection.execute(
                """
                INSERT INTO message_embeddings (
                    message_id,
                    model,
                    dimensions,
                    vector,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(message_id, model)
                DO UPDATE SET
                    dimensions = excluded.dimensions,
                    vector = excluded.vector,
                    created_at = excluded.created_at
                """,
                (
                    message_id,
                    model,
                    dimensions,
                    binary_vector,
                    created_at,
                ),
            )

            connection.commit()

    def get(
        self,
        message_id: int,
        model: str,
    ) -> list[float] | None:

        with closing(self.database.connect()) as connection:
            row = connection.execute(
                """
                SELECT dimensions, vector
                FROM message_embeddings
                WHERE message_id = ?
                  AND model = ?
                """,
                (message_id, model),
            ).fetchone()

            if row is None:
                return None

            return list(
                struct.unpack(
                    f"<{row['dimensions']}f",
                    row["vector"],
                )
            )