from contextlib import closing
from datetime import datetime, timezone
from typing import Literal

from celeste.memory.database import MemoryDatabase


class EpisodicRepository:

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

        self.database = database

    def add_message(
        self,
        role: Literal["user", "assistant"],
        content: str,
    ) -> int:

        created_at = datetime.now(timezone.utc).isoformat()

        with closing(self.database.connect()) as connection:

            cursor = connection.execute("""
                INSERT INTO episodic_messages (
                    role,
                    content,
                    created_at
                )
                VALUES (?, ?, ?)
            """, (
                role,
                content,
                created_at,
            ))

            connection.commit()

            return cursor.lastrowid

    def get_message(
        self,
        message_id: int,
    ) -> dict | None:

        with closing(self.database.connect()) as connection:

            row = connection.execute("""
                SELECT
                    id,
                    role,
                    content,
                    created_at
                FROM episodic_messages
                WHERE id = ?
            """, (message_id,)).fetchone()

        if row is None:
            return None

        return dict(row)

    def get_messages(self) -> list[dict]:

        with closing(self.database.connect()) as connection:

            rows = connection.execute("""
                SELECT
                    id,
                    role,
                    content,
                    created_at
                FROM episodic_messages
                ORDER BY id ASC
            """).fetchall()

        return [
            dict(row)
            for row in rows
        ]

    def get_recent_messages(
        self,
        limit: int = 20,
    ) -> list[dict]:

        if limit < 0:
            raise ValueError(
                "Message limit must be non-negative"
            )

        if limit == 0:
            return []

        with closing(self.database.connect()) as connection:

            rows = connection.execute("""
                SELECT
                    id,
                    role,
                    content,
                    created_at
                FROM episodic_messages
                ORDER BY id DESC
                LIMIT ?
            """, (limit,)).fetchall()

        return [
            dict(row)
            for row in reversed(rows)
        ]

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

            connection.execute("BEGIN")

            target = connection.execute("""
                SELECT
                    id,
                    role,
                    content,
                    created_at
                FROM episodic_messages
                WHERE id = ?
            """, (message_id,)).fetchone()

            if target is None:
                return []

            previous = connection.execute("""
                SELECT
                    id,
                    role,
                    content,
                    created_at
                FROM episodic_messages
                WHERE id < ?
                ORDER BY id DESC
                LIMIT ?
            """, (
                message_id,
                before,
            )).fetchall()

            following = connection.execute("""
                SELECT
                    id,
                    role,
                    content,
                    created_at
                FROM episodic_messages
                WHERE id > ?
                ORDER BY id ASC
                LIMIT ?
            """, (
                message_id,
                after,
            )).fetchall()

        return [
            dict(row)
            for row in [
                *reversed(previous),
                target,
                *following,
            ]
        ]