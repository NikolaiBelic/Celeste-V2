from collections.abc import Callable
from uuid import uuid4
from celeste.diagnostics.context import get_user_trace

from contextlib import closing
from heapq import nsmallest

import numpy as np

from celeste.memory.database import MemoryDatabase
from celeste.memory.retrieval.source import SearchSource
from celeste.embeddings.similarity import (
    vector_norm,
    cosine_similarity_batch,
)


BATCH_SIZE = 512


class VectorSearchBase:

    def __init__(
        self,
        database: MemoryDatabase,
        source: SearchSource,
    ) -> None:

        if not isinstance(source, SearchSource):
            raise ValueError("Invalid search source")

        self.database = database
        self.source = source

    def search(
        self,
        vector: list[float],
        model: str,
        limit: int = 5,
        date_from: str | None = None,
        date_to: str | None = None,
        *,
        score_observer: Callable[[int, float], None] | None = None,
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

        trace = get_user_trace(user_id)

        search_id = str(uuid4()) if trace else None

        if trace is not None:

            trace.emit(
                "retrieval.vector.started",
                {
                    "search_id": search_id,
                    "source": self.source.name,
                    "model": model,
                    "dimensions": dimensions,
                    "limit": limit,
                    "date_from": date_from,
                    "date_to": date_to,
                },
            )

        role_column = "m.role," if self.source.has_role else ""

        sql = f"""
            SELECT
                m.id,
                {role_column}
                m.content,
                m.created_at,
                e.vector
            FROM {self.source.embedding_table} AS e
            INNER JOIN {self.source.table} AS m
                ON m.id = e.{self.source.embedding_fk}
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

                    if trace is not None:

                        trace.emit(
                            "retrieval.vector.batch",
                            {
                                "search_id": search_id,
                                "source": self.source.name,
                                "candidates": [
                                    {
                                        "id": row["id"],
                                        "score": float(score),
                                    }
                                    for row, score in zip(
                                        rows, scores
                                    )
                                ],
                            },
                        )

                    for row, score in zip(rows, scores):

                        if score_observer is not None:
                            score_observer(row["id"], float(score))

                        yield {
                            self.source.id_key: row["id"],
                            "users_id": user_id,
                            **({"role": row["role"]} if self.source.has_role else {}),
                            "content": row["content"],
                            "created_at": row["created_at"],
                            "score": float(score),
                        }

            results = nsmallest(
                limit,
                scored_results(),
                key=lambda result: (
                    -result["score"],
                    result[self.source.id_key],
                ),
            )

        if trace is not None:

            trace.emit(
                "retrieval.vector.completed",
                {
                    "search_id": search_id,
                    "source": self.source.name,
                    "results": results,
                },
            )

        return results
