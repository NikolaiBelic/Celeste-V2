
import struct

from contextlib import closing
from datetime import datetime, timezone

from celeste.storage.database import Database


class EmbeddingRepository:

    def __init__(self, database: Database) -> None:
        self.database = database

    def save(
        self,
        users_id: int,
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

            cursor = connection.execute(
                """
                INSERT INTO episodic_embeddings (
                    episodic_messages_id,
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
                FROM episodic_messages
                WHERE users_id = ?
                  AND id = ?
                ON CONFLICT(episodic_messages_id, model)
                DO UPDATE SET
                    dimensions = excluded.dimensions,
                    vector = excluded.vector,
                    created_at = excluded.created_at
                """,
                (
                    model,
                    dimensions,
                    binary_vector,
                    created_at,
                    users_id,
                    message_id,
                ),
            )

            if cursor.rowcount == 0:
                raise ValueError(
                    "Message not found for this user"
                )

            connection.commit()

    def get(
        self,
        users_id: int,
        message_id: int,
        model: str,
    ) -> list[float] | None:

        with closing(self.database.connect()) as connection:

            row = connection.execute(
                """
                SELECT
                    e.dimensions,
                    e.vector
                FROM episodic_embeddings AS e
                INNER JOIN episodic_messages AS m
                    ON m.id = e.episodic_messages_id
                WHERE m.users_id = ?
                  AND m.id = ?
                  AND e.model = ?
                """,
                (
                    users_id,
                    message_id,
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
