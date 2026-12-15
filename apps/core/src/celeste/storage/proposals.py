
from contextlib import closing

from .database import Database
from .semantic import SemanticRepository


class ProposalRepository:

    OPERATIONS = {
        "ADD",
        "UPDATE",
        "CORRECT",
        "COMPLETE",
        "DUPLICATE",
    }

    def __init__(self, database: Database) -> None:
        self.database = database
        self.semantic = SemanticRepository(database)

    @staticmethod
    def _require_pending(connection, proposal_id: int):

        proposal = connection.execute(
            """
            SELECT *
            FROM semantic_proposals
            WHERE id = ?
            """,
            (proposal_id,),
        ).fetchone()

        if proposal is None:
            raise ValueError(
                f"Proposal {proposal_id} does not exist"
            )

        if proposal["status"] != "PENDING":
            raise ValueError(
                f"Proposal {proposal_id} is not pending"
            )

        return proposal

    @staticmethod
    def _get_evidence_ids(
        connection,
        proposal_id: int,
    ) -> list[int]:

        rows = connection.execute(
            """
            SELECT message_id
            FROM semantic_proposal_evidence
            WHERE proposal_id = ?
            ORDER BY message_id
            """,
            (proposal_id,),
        ).fetchall()

        return [row["message_id"] for row in rows]

    def _resolve(
        self,
        connection,
        proposal_id: int,
        status: str,
        reason: str,
    ) -> None:

        connection.execute(
            """
            UPDATE semantic_proposals
            SET status = ?,
                resolved_at = ?,
                resolution_reason = ?
            WHERE id = ?
            """,
            (
                status,
                self.semantic._timestamp(),
                reason,
                proposal_id,
            ),
        )

    # ======================================================
    # CREATION
    # ======================================================

    def add(
        self,
        content: str,
        message_ids: list[int],
        *,
        operation: str,
        target_id: int | None = None,
    ) -> int:

        content = self.semantic._validate_content(content)

        if operation not in self.OPERATIONS:
            raise ValueError(
                f"Unsupported proposal operation: {operation}"
            )

        if operation == "ADD" and target_id is not None:
            raise ValueError(
                "ADD proposals cannot have a target"
            )

        if operation != "ADD" and target_id is None:
            raise ValueError(
                f"{operation} proposals require a target"
            )

        with closing(self.database.connect()) as connection:
            with connection:

                connection.execute("BEGIN IMMEDIATE")

                evidence_ids = self.semantic._validate_evidence(
                    connection,
                    message_ids,
                )

                if target_id is not None:
                    self.semantic._require_active(
                        connection,
                        target_id,
                    )

                cursor = connection.execute(
                    """
                    INSERT INTO semantic_proposals (
                        operation,
                        target_id,
                        content,
                        status,
                        created_at
                    )
                    VALUES (?, ?, ?, 'PENDING', ?)
                    """,
                    (
                        operation,
                        target_id,
                        content,
                        self.semantic._timestamp(),
                    ),
                )

                proposal_id = cursor.lastrowid

                connection.executemany(
                    """
                    INSERT INTO semantic_proposal_evidence (
                        proposal_id,
                        message_id
                    )
                    VALUES (?, ?)
                    """,
                    [
                        (proposal_id, message_id)
                        for message_id in evidence_ids
                    ],
                )

                return proposal_id

    # ======================================================
    # READ OPERATIONS
    # ======================================================

    def get(self, proposal_id: int) -> dict | None:

        with closing(self.database.connect()) as connection:

            row = connection.execute(
                """
                SELECT *
                FROM semantic_proposals
                WHERE id = ?
                """,
                (proposal_id,),
            ).fetchone()

            return dict(row) if row is not None else None

    def get_pending(self) -> list[dict]:

        with closing(self.database.connect()) as connection:

            rows = connection.execute(
                """
                SELECT *
                FROM semantic_proposals
                WHERE status = 'PENDING'
                ORDER BY id
                """
            ).fetchall()

            return [dict(row) for row in rows]

    def get_evidence(
        self,
        proposal_id: int,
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
                FROM semantic_proposal_evidence AS e
                INNER JOIN messages AS m
                    ON m.id = e.message_id
                WHERE e.proposal_id = ?
                ORDER BY m.id
                """,
                (proposal_id,),
            ).fetchall()

            return [dict(row) for row in rows]

    # ======================================================
    # RESOLUTION
    # ======================================================

    def reject(
        self,
        proposal_id: int,
        *,
        reason: str,
    ) -> None:

        reason = reason.strip()

        if not reason:
            raise ValueError(
                "Rejection requires a reason"
            )

        with closing(self.database.connect()) as connection:
            with connection:

                connection.execute("BEGIN IMMEDIATE")

                self._require_pending(
                    connection,
                    proposal_id,
                )

                self._resolve(
                    connection,
                    proposal_id,
                    "REJECTED",
                    reason,
                )

    def apply(
        self,
        proposal_id: int,
        *,
        reason: str,
    ) -> int:

        reason = reason.strip()

        if not reason:
            raise ValueError(
                "Application requires a reason"
            )

        with closing(self.database.connect()) as connection:
            with connection:

                connection.execute("BEGIN IMMEDIATE")

                proposal = self._require_pending(
                    connection,
                    proposal_id,
                )

                evidence_ids = self._get_evidence_ids(
                    connection,
                    proposal_id,
                )

                operation = proposal["operation"]
                target_id = proposal["target_id"]
                content = proposal["content"]

                if operation == "ADD":

                    knowledge_id = self.semantic._add(
                        connection,
                        content,
                        evidence_ids,
                    )

                elif operation == "DUPLICATE":

                    self.semantic._add_evidence(
                        connection,
                        target_id,
                        evidence_ids,
                    )

                    knowledge_id = target_id

                elif operation in self.semantic.REVISION_STATUSES:

                    knowledge_id = self.semantic._revise(
                        connection,
                        target_id,
                        content,
                        evidence_ids,
                        operation=operation,
                    )

                else:
                    raise ValueError(
                        f"Unsupported operation: {operation}"
                    )

                self._resolve(
                    connection,
                    proposal_id,
                    "APPLIED",
                    reason,
                )

                return knowledge_id
