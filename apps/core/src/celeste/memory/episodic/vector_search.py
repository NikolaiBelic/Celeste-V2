from contextlib import closing
from heapq import nsmallest

import numpy as np

from celeste.memory.database import MemoryDatabase
from celeste.embeddings.similarity import (
    vector_norm,
    cosine_similarity_batch,
)


BATCH_SIZE = 512


class VectorSearch:

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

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
            raise ValueError(
                "Query embedding cannot be empty"
            )

        if limit <= 0:
            raise ValueError(
                "Search limit must be positive"
            )

        dimensions = len(vector)

        query_norm = vector_norm(vector)

        query = np.asarray(
            vector,
            dtype=np.float64,
        )

        user_id = self.database.user_id

        sql = """
            SELECT
                m.id,
                m.role,
                m.content,
                m.created_at,
                e.vector
            FROM episodic_embeddings AS e
            INNER JOIN episodic_messages AS m
                ON m.id = e.episodic_messages_id
            WHERE e.model = ?
              AND e.dimensions = ?
        """

        parameters = [
            model,
            dimensions,
        ]

        if date_from is not None:

            sql += " AND m.created_at >= ?"

            parameters.append(date_from)

        if date_to is not None:

            sql += " AND m.created_at < ?"

            parameters.append(date_to)

        with closing(self.database.connect()) as connection:

            cursor = connection.execute(
                sql,
                parameters,
            )

            def scored_results():

                while True:

                    rows = cursor.fetchmany(BATCH_SIZE)

                    if not rows:
                        break

                    raw_vectors = b"".join(
                        row["vector"]
                        for row in rows
                    )

                    vectors = np.frombuffer(
                        raw_vectors,
                        dtype="<f4",
                    ).reshape(
                        len(rows),
                        dimensions,
                    ).astype(
                        np.float64
                    )

                    scores = cosine_similarity_batch(
                        query,
                        vectors,
                        query_norm=query_norm,
                    )

                    for row, score in zip(rows, scores):

                        yield {
                            "message_id": row["id"],
                            "users_id": user_id,
                            "role": row["role"],
                            "content": row["content"],
                            "created_at": row["created_at"],
                            "score": float(score),
                        }

            return nsmallest(
                limit,
                scored_results(),
                key=lambda result: (
                    -result["score"],
                    result["message_id"],
                ),
            )