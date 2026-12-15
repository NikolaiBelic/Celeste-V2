
from contextlib import closing
from datetime import datetime, timezone

from .database import Database


class SemanticRepository:

    REVISION_STATUSES = {
        "UPDATE": "HISTORICAL",
        "CORRECT": "INVALIDATED",
        "COMPLETE": "COMPLETED",
    }

    def __init__(self, database: Database) -> None:
        self.database = database

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _validate_content(content: str) -> str:
        content = content.strip()

        if not content:
            raise ValueError("Knowledge content cannot be empty")

        return content

    @staticmethod
    def _validate_evidence(
        connection,
        message_ids: list[int],
    ) -> list[int]:

        unique_ids = list(dict.fromkeys(message_ids))

        if not unique_ids:
            raise ValueError(
                "Knowledge requires at least one evidence message"
            )

        for message_id in unique_ids:

            row = connection.execute(
                """
                SELECT role
                FROM messages
                WHERE id = ?
                """,
                (message_id,),
            ).fetchone()

            if row is None:
                raise ValueError(
                    f"Evidence message {message_id} does not exist"
                )

            if row["role"] != "user":
                raise ValueError(
                    f"Evidence message {message_id} "
                    "must belong to the user"
                )

        return unique_ids

    @staticmethod
    def _insert_evidence(
        connection,
        knowledge_id: int,
        message_ids: list[int],
    ) -> None:

        connection.executemany(
            """
            INSERT INTO semantic_evidence (
                knowledge_id,
                message_id
            )
            VALUES (?, ?)
            ON CONFLICT(knowledge_id, message_id)
            DO NOTHING
            """,
            [
                (knowledge_id, message_id)
                for message_id in message_ids
            ],
        )

    def add(
        self,
        content: str,
        message_ids: list[int],
    ) -> int:

        content = self._validate_content(content)

        with closing(self.database.connect()) as connection:
            with connection:

                connection.execute("BEGIN IMMEDIATE")

                evidence_ids = self._validate_evidence(
                    connection,
                    message_ids,
                )

                cursor = connection.execute(
                    """
                    INSERT INTO semantic_knowledge (
                        content,
                        status,
                        created_at
                    )
                    VALUES (?, 'ACTIVE', ?)
                    """,
                    (
                        content,
                        self._timestamp(),
                    ),
                )

                knowledge_id = cursor.lastrowid

                self._insert_evidence(
                    connection,
                    knowledge_id,
                    evidence_ids,
                )

                return knowledge_id

    def get(self, knowledge_id: int) -> dict | None:

        with closing(self.database.connect()) as connection:

            row = connection.execute(
                """
                SELECT *
                FROM semantic_knowledge
                WHERE id = ?
                """,
                (knowledge_id,),
            ).fetchone()

            return dict(row) if row is not None else None

    def get_active(self) -> list[dict]:

        with closing(self.database.connect()) as connection:

            rows = connection.execute(
                """
                SELECT *
                FROM semantic_knowledge
                WHERE status = 'ACTIVE'
                ORDER BY id
                """
            ).fetchall()

            return [dict(row) for row in rows]

    def get_evidence(
        self,
        knowledge_id: int,
    ) -> list[dict]:

        with closing(self.database.connect()) as connection:

            rows = connection.execute(
                """
                SELECT
                    m.id,
                    m.conversation_id,
                    m.role,
                    m.content,
                    m.created_at
                FROM semantic_evidence AS e
                INNER JOIN messages AS m
                    ON m.id = e.message_id
                WHERE e.knowledge_id = ?
                ORDER BY m.id
                """,
                (knowledge_id,),
            ).fetchall()

            return [dict(row) for row in rows]

    def add_evidence(
        self,
        knowledge_id: int,
        message_ids: list[int],
    ) -> None:

        with closing(self.database.connect()) as connection:
            with connection:

                connection.execute("BEGIN IMMEDIATE")

                knowledge = connection.execute(
                    """
                    SELECT id, status
                    FROM semantic_knowledge
                    WHERE id = ?
                    """,
                    (knowledge_id,),
                ).fetchone()

                if knowledge is None:
                    raise ValueError(
                        f"Knowledge {knowledge_id} does not exist"
                    )

                if knowledge["status"] != "ACTIVE":
                    raise ValueError(
                        "Evidence can only be added "
                        "to active knowledge"
                    )

                evidence_ids = self._validate_evidence(
                    connection,
                    message_ids,
                )

                self._insert_evidence(
                    connection,
                    knowledge_id,
                    evidence_ids,
                )

    def revise(
        self,
        knowledge_id: int,
        content: str,
        message_ids: list[int],
        *,
        operation: str,
    ) -> int:

        content = self._validate_content(content)

        if operation not in self.REVISION_STATUSES:
            raise ValueError(
                f"Unsupported revision operation: {operation}"
            )

        previous_status = self.REVISION_STATUSES[operation]

        with closing(self.database.connect()) as connection:
            with connection:

                connection.execute("BEGIN IMMEDIATE")

                previous = connection.execute(
                    """
                    SELECT *
                    FROM semantic_knowledge
                    WHERE id = ?
                    """,
                    (knowledge_id,),
                ).fetchone()

                if previous is None:
                    raise ValueError(
                        f"Knowledge {knowledge_id} does not exist"
                    )

                if previous["status"] != "ACTIVE":
                    raise ValueError(
                        "Only active knowledge can be revised"
                    )

                if previous["content"] == content:
                    raise ValueError(
                        "Revision must contain different knowledge"
                    )

                evidence_ids = self._validate_evidence(
                    connection,
                    message_ids,
                )

                connection.execute(
                    """
                    UPDATE semantic_knowledge
                    SET status = ?
                    WHERE id = ?
                    """,
                    (
                        previous_status,
                        knowledge_id,
                    ),
                )

                cursor = connection.execute(
                    """
                    INSERT INTO semantic_knowledge (
                        content,
                        status,
                        supersedes_id,
                        created_at
                    )
                    VALUES (?, 'ACTIVE', ?, ?)
                    """,
                    (
                        content,
                        knowledge_id,
                        self._timestamp(),
                    ),
                )

                new_knowledge_id = cursor.lastrowid

                self._insert_evidence(
                    connection,
                    new_knowledge_id,
                    evidence_ids,
                )

                return new_knowledge_id
