import sqlite3

from enum import StrEnum
from pathlib import Path
from contextlib import closing
from datetime import datetime, timezone

from celeste.storage.central import CentralDatabase
from celeste.memory.database import MemoryDatabase


class MemoryStoreStatus(StrEnum):

    PROVISIONING = "PROVISIONING"
    READY = "READY"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"
    DELETION_PENDING = "DELETION_PENDING"


class MemoryManager:

    def __init__(
        self,
        central_database: CentralDatabase,
        memory_dir: str | Path,
    ) -> None:

        self.central_database = central_database
        self.memory_dir = Path(memory_dir).resolve()

    def get_status(
        self,
        user_id: str,
    ) -> MemoryStoreStatus:

        MemoryDatabase.validate_user_id(user_id)

        with closing(
            self.central_database.connect()
        ) as connection:

            return self._get_status(
                connection,
                user_id,
            )

    def provision(
        self,
        user_id: str,
    ) -> MemoryDatabase:

        database = self._database_for(user_id)

        failure: Exception | None = None

        with closing(
            self.central_database.connect()
        ) as connection:

            with connection:

                connection.execute("BEGIN IMMEDIATE")

                status = self._get_status(
                    connection,
                    user_id,
                )

                if status not in (
                    MemoryStoreStatus.PROVISIONING,
                    MemoryStoreStatus.READY,
                ):
                    raise RuntimeError(
                        f"Cannot provision memory "
                        f"in state: {status}"
                    )

                try:

                    if (
                        status == MemoryStoreStatus.PROVISIONING
                        and not database.path.exists()
                    ):
                        database.create()

                    database.validate()

                    if status == MemoryStoreStatus.PROVISIONING:

                        self._verify_integrity(database)

                        self._set_status(
                            connection,
                            user_id,
                            MemoryStoreStatus.READY,
                        )

                except (
                    RuntimeError,
                    sqlite3.DatabaseError,
                    OSError,
                ) as error:

                    failure = error

                    if (
                        status == MemoryStoreStatus.PROVISIONING
                        or self._requires_recovery(database, error)
                    ):
                        self._set_status(
                            connection,
                            user_id,
                            MemoryStoreStatus.RECOVERY_REQUIRED,
                        )

        if failure is not None:

            raise RuntimeError(
                f"Memory provisioning failed: {failure}"
            ) from failure

        return database

    def for_user(
        self,
        user_id: str,
    ) -> MemoryDatabase:

        database = self._database_for(user_id)

        status = self.get_status(user_id)

        if status != MemoryStoreStatus.READY:
            raise RuntimeError(
                f"Memory is not available: {status}"
            )

        try:

            database.validate()

        except (
            RuntimeError,
            sqlite3.DatabaseError,
            OSError,
        ) as error:

            if self._requires_recovery(
                database,
                error,
            ):
                self._mark_recovery_required(user_id)

            raise RuntimeError(
                f"Memory access failed: {error}"
            ) from error

        return database

    def _database_for(
        self,
        user_id: str,
    ) -> MemoryDatabase:

        user_id = MemoryDatabase.validate_user_id(
            user_id
        )

        path = self.memory_dir / f"{user_id}.db"

        return MemoryDatabase(
            path,
            user_id,
        )

    @staticmethod
    def _get_status(
        connection: sqlite3.Connection,
        user_id: str,
    ) -> MemoryStoreStatus:

        row = connection.execute("""
            SELECT status
            FROM user_memory_stores
            WHERE users_id = ?
        """, (user_id,)).fetchone()

        if row is None:
            raise LookupError(
                "User memory store not found"
            )

        return MemoryStoreStatus(row["status"])

    @staticmethod
    def _set_status(
        connection: sqlite3.Connection,
        user_id: str,
        status: MemoryStoreStatus,
    ) -> None:

        now = datetime.now(timezone.utc).isoformat()

        connection.execute("""
            UPDATE user_memory_stores
            SET
                status = ?,
                updated_at = ?
            WHERE users_id = ?
        """, (
            status.value,
            now,
            user_id,
        ))

    def _mark_recovery_required(
        self,
        user_id: str,
    ) -> None:

        now = datetime.now(timezone.utc).isoformat()

        with closing(
            self.central_database.connect()
        ) as connection:

            with connection:

                connection.execute("""
                    UPDATE user_memory_stores
                    SET
                        status = 'RECOVERY_REQUIRED',
                        updated_at = ?
                    WHERE users_id = ?
                      AND status = 'READY'
                """, (
                    now,
                    user_id,
                ))

    @staticmethod
    def _verify_integrity(
        database: MemoryDatabase,
    ) -> None:

        with closing(database.connect()) as connection:

            integrity = connection.execute(
                "PRAGMA integrity_check"
            ).fetchall()

            if (
                len(integrity) != 1
                or integrity[0][0] != "ok"
            ):
                raise RuntimeError(
                    "Memory integrity check failed"
                )

            violations = connection.execute(
                "PRAGMA foreign_key_check"
            ).fetchall()

            if violations:
                raise RuntimeError(
                    "Memory foreign key check failed"
                )

    @staticmethod
    def _requires_recovery(
        database: MemoryDatabase,
        error: Exception,
    ) -> bool:

        if isinstance(error, RuntimeError):
            return True

        if not database.path.is_file():
            return True

        error_code = getattr(
            error,
            "sqlite_errorcode",
            None,
        )

        if error_code is None:
            return False

        primary_code = error_code & 0xFF

        return primary_code in (
            sqlite3.SQLITE_CORRUPT,
            sqlite3.SQLITE_NOTADB,
        )