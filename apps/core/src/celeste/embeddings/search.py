
import struct

from contextlib import closing

from celeste.storage.database import Database
from celeste.embeddings.similarity import cosine_similarity


class SemanticSearch:

    def __init__(self, database: Database) -> None:
        self.database = database

    def search(
        self,
        vector: list[float],
        model: str,
        limit: int = 5,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict]:

        if not vector:
            raise ValueError("Query embedding cannot be empty")

        if limit <= 0:
            raise ValueError("Search limit must be positive")

        sql = """
            SELECT
                m.id,
                m.conversation_id,
                m.role,
                m.content,
                m.created_at,
                e.dimensions,
                e.vector
            FROM message_embeddings e
            INNER JOIN messages m
                ON m.id = e.message_id
            WHERE e.model = ?
              AND e.dimensions = ?
        """

        parameters = [model, len(vector)]

        if date_from is not None:
            sql += " AND m.created_at >= ?"
            parameters.append(date_from)

        if date_to is not None:
            sql += " AND m.created_at < ?"
            parameters.append(date_to)

        results = []

        with closing(self.database.connect()) as connection:

            rows = connection.execute(
                sql,
                parameters,
            )

            for row in rows:
                stored_vector = list(
                    struct.unpack(
                        f"<{row['dimensions']}f",
                        row["vector"],
                    )
                )

                score = cosine_similarity(
                    vector,
                    stored_vector,
                )

                results.append({
                    "message_id": row["id"],
                    "conversation_id": row["conversation_id"],
                    "role": row["role"],
                    "content": row["content"],
                    "created_at": row["created_at"],
                    "score": score,
                })

        results.sort(
            key=lambda result: result["score"],
            reverse=True,
        )

        return results[:limit]
