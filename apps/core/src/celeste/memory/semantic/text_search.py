import re

from contextlib import closing

from celeste.memory.database import MemoryDatabase


class SemanticTextSearch:

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

        self.database = database

    def search(
        self,
        query: str,
        limit: int = 5,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict]:

        if limit <= 0:
            raise ValueError(
                "Search limit must be positive"
            )

        terms = re.findall(r"[^\W_]+", query)

        if not terms:
            return []

        terms = list(dict.fromkeys(
            term.lower() for term in terms
        ))

        fts_query = " OR ".join(
            f'"{term}"' for term in terms
        )

        sql = """
            SELECT
                m.id AS observation_id,
                m.content,
                m.created_at,
                bm25(semantic_observations_fts) AS score
            FROM semantic_observations_fts
            INNER JOIN semantic_observations AS m
                ON m.id = semantic_observations_fts.rowid
            WHERE semantic_observations_fts MATCH ?
        """

        parameters = [fts_query]

        if date_from is not None:

            sql += " AND m.created_at >= ?"

            parameters.append(date_from)

        if date_to is not None:

            sql += " AND m.created_at < ?"

            parameters.append(date_to)

        sql += """
            ORDER BY score ASC, m.id DESC
            LIMIT ?
        """

        parameters.append(limit)

        user_id = self.database.user_id

        with closing(self.database.connect()) as connection:

            rows = connection.execute(
                sql,
                parameters,
            ).fetchall()

        return [
            {
                **dict(row),
                "users_id": user_id,
            }
            for row in rows
        ]