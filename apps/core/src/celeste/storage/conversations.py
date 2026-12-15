from contextlib import closing
from datetime import datetime, timezone
from typing import Literal

from celeste.storage.database import Database


class ConversationRepository:

    def __init__(self, database: Database) -> None:
        self.database = database

    def create(self) -> int:
        created_at = datetime.now(timezone.utc).isoformat()

        with closing(self.database.connect()) as connection:
            cursor = connection.execute(
                """
                INSERT INTO conversations (created_at)
                VALUES (?)
                """,
                (created_at,),
            )

            connection.commit()

            return cursor.lastrowid

    def add_message(
        self,
        conversation_id: int,
        role: Literal["user", "assistant"],
        content: str,
    ) -> int:
        created_at = datetime.now(timezone.utc).isoformat()

        with closing(self.database.connect()) as connection:
            cursor = connection.execute(
                """
                INSERT INTO messages (
                    conversation_id,
                    role,
                    content,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (conversation_id, role, content, created_at),
            )

            connection.commit()

            return cursor.lastrowid

    def get_messages(
        self,
        conversation_id: int,
    ) -> list[dict]:

        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, conversation_id, role,
                       content, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()

            return [dict(row) for row in rows]

    def get_recent_messages(
        self,
        conversation_id: int,
        limit: int = 20,
    ) -> list[dict]:

        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, conversation_id, role,
                       content, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()

            return [dict(row) for row in reversed(rows)]


    def get_message_context(
        self,
        message_id: int,
        before: int = 2,
        after: int = 2,
    ) -> list[dict]:

        if before < 0 or after < 0:
            raise ValueError(
                "Context limits must be non-negative"
            )

        with closing(self.database.connect()) as connection:

            target = connection.execute(
                """
                SELECT *
                FROM messages
                WHERE id = ?
                """,
                (message_id,),
            ).fetchone()

            if target is None:
                return []

            conversation_id = target["conversation_id"]

            previous = connection.execute(
                """
                SELECT *
                FROM messages
                WHERE conversation_id = ?
                  AND id < ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (
                    conversation_id,
                    message_id,
                    before,
                ),
            ).fetchall()

            following = connection.execute(
                """
                SELECT *
                FROM messages
                WHERE conversation_id = ?
                  AND id > ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (
                    conversation_id,
                    message_id,
                    after,
                ),
            ).fetchall()

        return [
            dict(row)
            for row in [
                *reversed(previous),
                target,
                *following,
            ]
        ]
