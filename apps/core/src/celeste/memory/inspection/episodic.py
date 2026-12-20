from contextlib import closing
from dataclasses import dataclass
from typing import Literal

from celeste.memory.database import MemoryDatabase

from celeste.embeddings.repository import EmbeddingSource

from celeste.memory.inspection.common import (
    MAX_PAGE_SIZE,
    MessageRole,
    EmbeddingMetadata,
    validate_page_limit,
    validate_cursor,
    read_embedding_metadata,
)



LearningOutcome = Literal["LEARNED", "SKIPPED"]


@dataclass(frozen=True, slots=True)
class LearningMetadata:

    outcome: LearningOutcome
    observation_id: int | None
    processed_at: str


@dataclass(frozen=True, slots=True)
class EpisodicInspectionEntry:

    id: int
    role: MessageRole
    content: str
    created_at: str
    embeddings: tuple[EmbeddingMetadata, ...]
    learning: LearningMetadata | None


@dataclass(frozen=True, slots=True)
class EpisodicInspectionPage:

    user_id: str
    total: int
    messages: tuple[EpisodicInspectionEntry, ...]
    next_before_id: int | None


class EpisodicInspector:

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
        role: MessageRole | None = None,
    ) -> EpisodicInspectionPage:

        validate_page_limit(limit)
        validate_cursor(before_id)

        if role not in (None, "user", "assistant"):
            raise ValueError(
                "Invalid message role"
            )

        filters = []
        parameters = []

        if role is not None:
            filters.append("m.role = ?")
            parameters.append(role)

        count_where = (
            "WHERE " + " AND ".join(filters)
            if filters
            else ""
        )

        with closing(self.database.connect()) as connection:

            connection.execute(
                "PRAGMA query_only = ON"
            )

            connection.execute("BEGIN")

            total = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM episodic_messages AS m
                {count_where}
                """,
                parameters,
            ).fetchone()[0]

            if before_id is not None:
                filters.append("m.id < ?")
                parameters.append(before_id)

            page_where = (
                "WHERE " + " AND ".join(filters)
                if filters
                else ""
            )

            rows = connection.execute(
                f"""
                SELECT
                    m.id,
                    m.role,
                    m.content,
                    m.created_at,
                    l.outcome,
                    l.semantic_observations_id,
                    l.processed_at
                FROM episodic_messages AS m
                LEFT JOIN semantic_learning_results AS l
                    ON l.episodic_messages_id = m.id
                {page_where}
                ORDER BY m.id DESC
                LIMIT ?
                """,
                [*parameters, limit + 1],
            ).fetchall()

            has_more = len(rows) > limit

            rows = rows[:limit]

            embeddings = read_embedding_metadata(
                connection,
                EmbeddingSource.EPISODIC,
                [row["id"] for row in rows],
            )

            messages = []

            for row in rows:

                learning = None

                if row["outcome"] is not None:

                    learning = LearningMetadata(
                        outcome=row["outcome"],
                        observation_id=(
                            row["semantic_observations_id"]
                        ),
                        processed_at=row["processed_at"],
                    )

                messages.append(
                    EpisodicInspectionEntry(
                        id=row["id"],
                        role=row["role"],
                        content=row["content"],
                        created_at=row["created_at"],
                        embeddings=tuple(
                            embeddings[row["id"]]
                        ),
                        learning=learning,
                    )
                )

            return EpisodicInspectionPage(
                user_id=self.database.user_id,
                total=total,
                messages=tuple(messages),
                next_before_id=(
                    rows[-1]["id"]
                    if has_more
                    else None
                ),
            )