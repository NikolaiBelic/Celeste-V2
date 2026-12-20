import sqlite3

from celeste.diagnostics.context import get_user_trace

from contextlib import closing
from datetime import datetime, timezone

from celeste.memory.database import MemoryDatabase
from celeste.memory.semantic.repository import (
    insert_observation,
)


class LearningRepository:

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

        self.database = database

    def get_result(
        self,
        message_id: int,
    ) -> dict | None:

        with closing(self.database.connect()) as connection:

            return self._get_result(
                connection,
                message_id,
            )

    @staticmethod
    def _get_result(
        connection: sqlite3.Connection,
        message_id: int,
    ) -> dict | None:

        row = connection.execute(
            """
            SELECT
                episodic_messages_id,
                semantic_observations_id,
                outcome,
                processed_at
            FROM semantic_learning_results
            WHERE episodic_messages_id = ?
            """,
            (message_id,),
        ).fetchone()

        if row is None:
            return None

        return dict(row)

    def record_result(
        self,
        message_id: int,
        observation: str | None,
    ) -> dict:

        if observation is not None:

            observation = observation.strip()

            if not observation:
                raise ValueError(
                    "Observation content cannot be empty"
                )

        with closing(self.database.connect()) as connection:

            with connection:

                connection.execute(
                    "BEGIN IMMEDIATE"
                )

                existing = self._get_result(
                    connection,
                    message_id,
                )

                if existing is not None:

                    result = existing

                else:

                    message = connection.execute(
                        """
                        SELECT role
                        FROM episodic_messages
                        WHERE id = ?
                        """,
                        (message_id,),
                    ).fetchone()

                    if message is None:

                        raise ValueError(
                            "Source message not found"
                        )

                    if message["role"] != "user":

                        raise ValueError(
                            "Learning requires a user message"
                        )

                    observation_id = None

                    if observation is None:

                        outcome = "SKIPPED"

                    else:

                        observation_id = insert_observation(
                            connection,
                            observation,
                            evidence_message_ids=[
                                message_id,
                            ],
                        )

                        outcome = "LEARNED"

                    processed_at = datetime.now(
                        timezone.utc
                    ).isoformat()

                    connection.execute(
                        """
                        INSERT INTO semantic_learning_results (
                            episodic_messages_id,
                            semantic_observations_id,
                            outcome,
                            processed_at
                        )
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            message_id,
                            observation_id,
                            outcome,
                            processed_at,
                        ),
                    )

                    result = {
                        "episodic_messages_id": message_id,
                        "semantic_observations_id": observation_id,
                        "outcome": outcome,
                        "processed_at": processed_at,
                    }


        trace = get_user_trace(
            self.database.user_id
        )

        if trace is not None:

            if existing is not None:

                trace.emit(
                    "learning.persistence.reused",
                    {
                        "message_id": message_id,
                        "discarded_candidate": observation,
                        "result": result,
                    },
                )

            else:

                trace.emit(
                    "learning.persistence.completed",
                    {
                        "message_id": message_id,
                        "result": result,
                        "observation": observation,
                        "evidence_message_ids": (
                            [message_id]
                            if observation_id is not None
                            else []
                        ),
                    },
                )

        return result
