import sqlite3

from dataclasses import dataclass
from typing import Literal

from celeste.embeddings.repository import EmbeddingSource


MAX_PAGE_SIZE = 200

MAX_SQLITE_ID = 2**63 - 1

MessageRole = Literal["user", "assistant"]


@dataclass(frozen=True, slots=True)
class EmbeddingMetadata:

    model: str
    dimensions: int
    created_at: str


def validate_page_limit(limit: int) -> None:

    if (
        type(limit) is not int
        or not 1 <= limit <= MAX_PAGE_SIZE
    ):
        raise ValueError(
            f"Page limit must be between "
            f"1 and {MAX_PAGE_SIZE}"
        )


def validate_cursor(cursor: int | None) -> None:

    if cursor is not None and (
        type(cursor) is not int
        or not 1 <= cursor <= MAX_SQLITE_ID
    ):
        raise ValueError(
            "Cursor must be a positive SQLite integer"
        )


def read_embedding_metadata(
    connection: sqlite3.Connection,
    source: EmbeddingSource,
    entity_ids: list[int],
) -> dict[int, tuple[EmbeddingMetadata, ...]]:

    if not isinstance(source, EmbeddingSource):
        raise ValueError("Invalid embedding source")

    if not entity_ids:
        return {}

    _, table, foreign_key, _ = source.value

    placeholders = ", ".join(
        "?"
        for _ in entity_ids
    )

    rows = connection.execute(
        f"""
        SELECT
            {foreign_key} AS entity_id,
            model,
            dimensions,
            created_at
        FROM {table}
        WHERE {foreign_key} IN ({placeholders})
        ORDER BY
            {foreign_key} ASC,
            model ASC
        """,
        entity_ids,
    ).fetchall()

    grouped: dict[int, list[EmbeddingMetadata]] = {
        entity_id: []
        for entity_id in entity_ids
    }

    for row in rows:

        grouped[row["entity_id"]].append(
            EmbeddingMetadata(
                model=row["model"],
                dimensions=row["dimensions"],
                created_at=row["created_at"],
            )
        )

    return {
        entity_id: tuple(embeddings)
        for entity_id, embeddings in grouped.items()
    }