import re

from contextlib import closing

from celeste.memory.database import MemoryDatabase
from celeste.memory.retrieval.source import SearchSource


class TextSearchBase:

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

        role_column = "m.role," if self.source.has_role else ""

        sql = f"""
            SELECT
                m.id AS {self.source.id_key},
                {role_column}
                m.content,
                m.created_at,
                bm25({self.source.fts_table}) AS score
            FROM {self.source.fts_table}
            INNER JOIN {self.source.table} AS m
                ON m.id = {self.source.fts_table}.rowid
            WHERE {self.source.fts_table} MATCH ?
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
