import sqlite3

from collections.abc import Iterable
from contextlib import closing
from datetime import datetime, timezone

from celeste.memory.database import MemoryDatabase

def insert_observation(
    connection: sqlite3.Connection,
    content: str,
    evidence_message_ids: Iterable[int] = (),
) -> int:

    content = content.strip()

    if not content:
        raise ValueError(
            "Observation content cannot be empty"
        )

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    evidence_ids = list(
        dict.fromkeys(evidence_message_ids)
    )

    cursor = connection.execute(
        """
        INSERT INTO semantic_observations (
            content,
            created_at
        )
        VALUES (?, ?)
        """,
        (
            content,
            created_at,
        ),
    )

    observation_id = cursor.lastrowid

    if evidence_ids:

        connection.executemany(
            """
            INSERT INTO semantic_evidence (
                semantic_observations_id,
                episodic_messages_id
            )
            VALUES (?, ?)
            """,
            [
                (
                    observation_id,
                    message_id,
                )
                for message_id in evidence_ids
            ],
        )

    return observation_id

class SemanticRepository:

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

        self.database = database

    def add_observation(
        self,
        content: str,
        evidence_message_ids: Iterable[int] = (),
    ) -> int:

        with closing(self.database.connect()) as connection:

            with connection:

                return insert_observation(
                    connection,
                    content,
                    evidence_message_ids,
                )
            
    def get_observation(
        self,
        observation_id: int,
    ) -> dict | None:

        with closing(self.database.connect()) as connection:

            row = connection.execute(
                """
                SELECT
                    id,
                    content,
                    created_at
                FROM semantic_observations
                WHERE id = ?
                """,
                (observation_id,),
            ).fetchone()

        if row is None:
            return None

        return dict(row)

    def get_observations(
        self,
    ) -> list[dict]:

        with closing(self.database.connect()) as connection:

            rows = connection.execute("""
                SELECT
                    id,
                    content,
                    created_at
                FROM semantic_observations
                ORDER BY id ASC
            """).fetchall()

        return [
            dict(row)
            for row in rows
        ]

    def get_recent_observations(
        self,
        limit: int = 20,
    ) -> list[dict]:

        if limit <= 0:
            raise ValueError(
                "Observation limit must be positive"
            )

        with closing(self.database.connect()) as connection:

            rows = connection.execute(
                """
                SELECT
                    id,
                    content,
                    created_at
                FROM semantic_observations
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            dict(row)
            for row in reversed(rows)
        ]

    def count(self) -> int:

        with closing(self.database.connect()) as connection:

            return connection.execute(
                """
                SELECT COUNT(*)
                FROM semantic_observations
                """
            ).fetchone()[0]