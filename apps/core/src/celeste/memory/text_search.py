
import re

from contextlib import closing

from celeste.storage.database import Database


class TextSearch:

    def __init__(self, database: Database) -> None:
        self.database = database

    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[dict]:

        if limit <= 0:
            raise ValueError("Search limit must be positive")

        terms = re.findall(r"[^\W_]+", query)

        if not terms:
            return []

        terms = list(dict.fromkeys(
            term.lower() for term in terms
        ))

        fts_query = " OR ".join(
            f'"{term}"' for term in terms
        )

        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                """
                SELECT
                    m.id AS message_id,
                    m.conversation_id,
                    m.role,
                    m.content,
                    m.created_at,
                    bm25(messages_fts) AS score
                FROM messages_fts
                INNER JOIN messages m
                    ON m.id = messages_fts.rowid
                WHERE messages_fts MATCH ?
                ORDER BY score ASC, m.id DESC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()

        return [dict(row) for row in rows]
