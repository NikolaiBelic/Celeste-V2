from collections.abc import Iterable
from contextlib import closing

from celeste.memory.database import MemoryDatabase


class EvidenceRepository:

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

        self.database = database

    def add_evidence(
        self,
        observation_id: int,
        message_ids: Iterable[int],
    ) -> int:

        evidence_ids = list(
            dict.fromkeys(message_ids)
        )

        if not evidence_ids:
            return 0

        with closing(self.database.connect()) as connection:

            with connection:

                cursor = connection.executemany(
                    """
                    INSERT INTO semantic_evidence (
                        semantic_observations_id,
                        episodic_messages_id
                    )
                    VALUES (?, ?)
                    ON CONFLICT (
                        semantic_observations_id,
                        episodic_messages_id
                    )
                    DO NOTHING
                    """,
                    [
                        (
                            observation_id,
                            message_id,
                        )
                        for message_id in evidence_ids
                    ],
                )

                inserted = cursor.rowcount

        return inserted

    def get_messages(
        self,
        observation_id: int,
    ) -> list[dict]:

        with closing(self.database.connect()) as connection:

            rows = connection.execute(
                """
                SELECT
                    m.id,
                    m.role,
                    m.content,
                    m.created_at
                FROM semantic_evidence AS e
                INNER JOIN episodic_messages AS m
                    ON m.id = e.episodic_messages_id
                WHERE e.semantic_observations_id = ?
                ORDER BY m.id ASC
                """,
                (observation_id,),
            ).fetchall()

        return [
            dict(row)
            for row in rows
        ]

    def get_messages_for_observations(
        self, observation_ids: Iterable[int],
    ) -> dict[int, list[dict]]:
        grouped = {oid: [] for oid in observation_ids}
        if not grouped:
            return grouped
        placeholders = ','.join('?' for _ in grouped)
        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT e.semantic_observations_id, m.id, m.role, m.content, m.created_at
                FROM semantic_evidence AS e
                INNER JOIN episodic_messages AS m ON m.id = e.episodic_messages_id
                WHERE e.semantic_observations_id IN ({placeholders})
                ORDER BY e.semantic_observations_id, m.id ASC
                """,
                tuple(grouped),
            ).fetchall()
        for row in rows:
            message = dict(row)
            grouped[message.pop('semantic_observations_id')].append(message)
        return grouped

    def get_observations(
        self,
        message_id: int,
    ) -> list[dict]:

        with closing(self.database.connect()) as connection:

            rows = connection.execute(
                """
                SELECT
                    o.id,
                    o.content,
                    o.created_at
                FROM semantic_evidence AS e
                INNER JOIN semantic_observations AS o
                    ON o.id = e.semantic_observations_id
                WHERE e.episodic_messages_id = ?
                ORDER BY o.id ASC
                """,
                (message_id,),
            ).fetchall()

        return [
            dict(row)
            for row in rows
        ]