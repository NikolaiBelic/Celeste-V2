import re

from contextlib import closing

from celeste.memory.database import MemoryDatabase


class TextSearch:

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

        self.database = database

    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[dict]:

        if limit <= 0:
            raise ValueError(
                "Search limit must be positive"
            )

        terms = re.findall(
            r"[^\W_]+",
            query,
        )

        if not terms:
            return []

        terms = list(dict.fromkeys(
            term.lower()
            for term in terms
        ))

        fts_query = " OR ".join(
            f'"{term}"'
            for term in terms
        )

        with closing(self.database.connect()) as connection:

            rows = connection.execute("""
                SELECT
                    m.id AS message_id,
                    m.role,
                    m.content,
                    m.created_at,
                    bm25(episodic_messages_fts) AS score
                FROM episodic_messages_fts
                INNER JOIN episodic_messages AS m
                    ON m.id = episodic_messages_fts.rowid
                WHERE episodic_messages_fts MATCH ?
                ORDER BY score ASC, m.id DESC
                LIMIT ?
            """, (
                fts_query,
                limit,
            )).fetchall()

        return [
            {
                **dict(row),
                "users_id": self.database.user_id,
            }
            for row in rows
        ]