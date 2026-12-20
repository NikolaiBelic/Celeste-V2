from contextlib import closing
from dataclasses import dataclass

from celeste.memory.database import MemoryDatabase
from celeste.embeddings.repository import EmbeddingSource

from celeste.memory.inspection.common import (
    MAX_SQLITE_ID,
    MessageRole,
    EmbeddingMetadata,
    validate_cursor,
    validate_page_limit,
    read_embedding_metadata,
)


@dataclass(frozen=True, slots=True)
class LearningSource:

    message_id: int
    processed_at: str


@dataclass(frozen=True, slots=True)
class SemanticInspectionEntry:

    id: int
    content: str
    created_at: str
    embeddings: tuple[EmbeddingMetadata, ...]
    evidence_count: int
    learning_source: LearningSource | None


@dataclass(frozen=True, slots=True)
class SemanticInspectionPage:

    user_id: str
    total: int
    observations: tuple[SemanticInspectionEntry, ...]
    next_before_id: int | None


@dataclass(frozen=True, slots=True)
class EvidenceEntry:

    id: int
    role: MessageRole
    content: str
    created_at: str


@dataclass(frozen=True, slots=True)
class EvidencePage:

    user_id: str
    observation_id: int
    total: int
    messages: tuple[EvidenceEntry, ...]
    next_after_id: int | None


class SemanticInspector:

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

        self.database = database

    def get_page(
        self,
        *,
        limit: int = 50,
        before_id: int | None = None,
    ) -> SemanticInspectionPage:

        validate_page_limit(limit)
        validate_cursor(before_id)

        with closing(self.database.connect()) as connection:

            connection.execute(
                "PRAGMA query_only = ON"
            )

            connection.execute("BEGIN")

            total = connection.execute("""
                SELECT COUNT(*)
                FROM semantic_observations
            """).fetchone()[0]

            where = ""
            parameters = []

            if before_id is not None:

                where = "WHERE o.id < ?"
                parameters.append(before_id)

            rows = connection.execute(
                f"""
                SELECT
                    o.id,
                    o.content,
                    o.created_at,

                    (
                        SELECT COUNT(*)
                        FROM semantic_evidence AS e
                        WHERE e.semantic_observations_id
                            = o.id
                    ) AS evidence_count,

                    l.episodic_messages_id
                        AS learning_message_id,

                    l.processed_at

                FROM semantic_observations AS o

                LEFT JOIN semantic_learning_results AS l
                    ON l.semantic_observations_id = o.id

                {where}

                ORDER BY o.id DESC
                LIMIT ?
                """,
                [*parameters, limit + 1],
            ).fetchall()

            has_more = len(rows) > limit

            rows = rows[:limit]

            embeddings = read_embedding_metadata(
                connection,
                EmbeddingSource.SEMANTIC,
                [row["id"] for row in rows],
            )

            observations = []

            for row in rows:

                learning_source = None

                if row["learning_message_id"] is not None:

                    learning_source = LearningSource(
                        message_id=row["learning_message_id"],
                        processed_at=row["processed_at"],
                    )

                observations.append(
                    SemanticInspectionEntry(
                        id=row["id"],
                        content=row["content"],
                        created_at=row["created_at"],
                        embeddings=embeddings[row["id"]],
                        evidence_count=row["evidence_count"],
                        learning_source=learning_source,
                    )
                )

            return SemanticInspectionPage(
                user_id=self.database.user_id,
                total=total,
                observations=tuple(observations),
                next_before_id=(
                    rows[-1]["id"]
                    if has_more
                    else None
                ),
            )

    def get_evidence_page(
        self,
        observation_id: int,
        *,
        limit: int = 50,
        after_id: int | None = None,
    ) -> EvidencePage:

        if (
            type(observation_id) is not int
            or not 1 <= observation_id <= MAX_SQLITE_ID
        ):
            raise ValueError(
                "Invalid observation ID"
            )

        validate_page_limit(limit)
        validate_cursor(after_id)

        with closing(self.database.connect()) as connection:

            connection.execute(
                "PRAGMA query_only = ON"
            )

            connection.execute("BEGIN")

            exists = connection.execute("""
                SELECT 1
                FROM semantic_observations
                WHERE id = ?
            """, (
                observation_id,
            )).fetchone()

            if exists is None:
                raise LookupError(
                    "Observation not found"
                )

            total = connection.execute("""
                SELECT COUNT(*)
                FROM semantic_evidence
                WHERE semantic_observations_id = ?
            """, (
                observation_id,
            )).fetchone()[0]

            parameters = [observation_id]
            cursor_filter = ""

            if after_id is not None:

                cursor_filter = "AND e.episodic_messages_id > ?"

                parameters.append(after_id)

            rows = connection.execute(
                f"""
                SELECT
                    m.id,
                    m.role,
                    m.content,
                    m.created_at
                FROM semantic_evidence AS e

                INNER JOIN episodic_messages AS m
                    ON m.id = e.episodic_messages_id

                WHERE e.semantic_observations_id = ?

                {cursor_filter}

                ORDER BY e.episodic_messages_id ASC
                LIMIT ?
                """,
                [*parameters, limit + 1],
            ).fetchall()

            has_more = len(rows) > limit

            rows = rows[:limit]

            return EvidencePage(
                user_id=self.database.user_id,
                observation_id=observation_id,
                total=total,
                messages=tuple(
                    EvidenceEntry(
                        id=row["id"],
                        role=row["role"],
                        content=row["content"],
                        created_at=row["created_at"],
                    )
                    for row in rows
                ),
                next_after_id=(
                    rows[-1]["id"]
                    if has_more
                    else None
                ),
            )