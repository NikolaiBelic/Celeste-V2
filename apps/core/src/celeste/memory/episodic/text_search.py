
import re

from contextlib import closing

from celeste.storage.database import Database


class TextSearch:

    def __init__(self, database: Database) -> None:
        self.database = database

    def search(
        self,
        users_id: int,
        query: str,
        limit: int = 5,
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

        with closing(self.database.connect()) as connection:

            rows = connection.execute(
                """
                SELECT
                    m.id AS message_id,
                    m.users_id,
                    m.role,
                    m.content,
                    m.created_at,
                    bm25(episodic_messages_fts) AS score
                FROM episodic_messages_fts
                INNER JOIN episodic_messages AS m
                    ON m.id = episodic_messages_fts.rowid
                WHERE episodic_messages_fts MATCH ?
                  AND m.users_id = ?
                ORDER BY score ASC, m.id DESC
                LIMIT ?
                """,
                (
                    fts_query,
                    users_id,
                    limit,
                ),
            ).fetchall()

        return [dict(row) for row in rows]
