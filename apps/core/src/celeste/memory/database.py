import sqlite3

from uuid import UUID
from pathlib import Path
from datetime import datetime, timezone

from celeste.storage.sqlite import SQLiteDatabase
from celeste.storage.schema import memory


class MemoryDatabase(SQLiteDatabase):

    application_id = memory.APPLICATION_ID
    schema_version = memory.SCHEMA_VERSION
    schema_sql = memory.SCHEMA_SQL
    required_tables = memory.REQUIRED_TABLES

    def __init__(
        self,
        path: str | Path,
        user_id: str,
    ) -> None:

        super().__init__(path)

        self._user_id = self.validate_user_id(
            user_id
        )

    @property
    def user_id(self) -> str:
        return self._user_id

    def create(self) -> None:
        self._create_schema()

    def _initialize_metadata(
        self,
        connection: sqlite3.Connection,
    ) -> None:

        now = datetime.now(timezone.utc).isoformat()

        connection.execute("""
            INSERT INTO memory_metadata (
                id,
                users_id,
                created_at
            )
            VALUES (1, ?, ?)
        """, (
            self.user_id,
            now,
        ))

    def _validate_metadata(
        self,
        connection: sqlite3.Connection,
    ) -> None:

        rows = connection.execute("""
            SELECT
                id,
                users_id
            FROM memory_metadata
        """).fetchall()

        if len(rows) != 1 or rows[0]["id"] != 1:
            raise RuntimeError(
                "Invalid memory metadata"
            )

        if rows[0]["users_id"] != self.user_id:
            raise RuntimeError(
                "Memory owner mismatch"
            )

    @staticmethod
    def validate_user_id(user_id: str) -> str:

        if not isinstance(user_id, str):
            raise ValueError(
                "Invalid user UUID"
            )

        try:
            identifier = UUID(user_id)

        except ValueError as error:
            raise ValueError(
                "Invalid user UUID"
            ) from error

        if (
            identifier.version != 4
            or str(identifier) != user_id
        ):
            raise ValueError(
                "User ID must be a canonical UUID v4"
            )

        return user_id