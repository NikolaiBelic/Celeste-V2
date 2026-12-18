import sqlite3

from contextlib import closing
from pathlib import Path
from typing import ClassVar


class SQLiteDatabase:

    application_id: ClassVar[int]
    schema_version: ClassVar[int]
    schema_sql: ClassVar[str]
    required_tables: ClassVar[frozenset[str]]

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()

    def _open_connection(self) -> sqlite3.Connection:

        connection = sqlite3.connect(
            f"{self.path.as_uri()}?mode=rw",
            uri=True,
            timeout=5.0,
            autocommit=sqlite3.LEGACY_TRANSACTION_CONTROL,
        )

        try:

            connection.row_factory = sqlite3.Row

            connection.execute(
                "PRAGMA foreign_keys = ON"
            )

            connection.execute(
                "PRAGMA synchronous = FULL"
            )

            return connection

        except Exception:

            connection.close()
            raise

    def connect(self) -> sqlite3.Connection:

        connection = self._open_connection()

        try:
            self._validate_connection(connection)
            return connection

        except Exception:
            connection.close()
            raise

    def validate(self) -> None:

        with closing(self.connect()):
            pass

    def _create_schema(self) -> None:

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Exclusive creation: never overwrite an existing file.
        with self.path.open("xb"):
            pass

        with closing(self._open_connection()) as connection:

            try:
                journal_mode = connection.execute(
                    "PRAGMA journal_mode = DELETE"
                ).fetchone()[0]

                if journal_mode.lower() != "delete":

                    raise RuntimeError(
                        "Unable to configure database journal mode"
                    )

                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + self.schema_sql
                )

                self._initialize_metadata(connection)

                connection.execute(
                    f"PRAGMA application_id = {self.application_id}"
                )

                connection.execute(
                    f"PRAGMA user_version = {self.schema_version}"
                )

                self._validate_connection(connection)

                connection.commit()

            except Exception:
                connection.rollback()
                raise

    def _validate_connection(
        self,
        connection: sqlite3.Connection,
    ) -> None:

        application_id = connection.execute(
            "PRAGMA application_id"
        ).fetchone()[0]

        if application_id != self.application_id:
            raise RuntimeError(
                "Invalid database application ID. "
                f"Expected: {self.application_id}. "
                f"Found: {application_id}"
            )

        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        if version != self.schema_version:
            raise RuntimeError(
                "Unsupported database schema version. "
                f"Expected: {self.schema_version}. "
                f"Found: {version}"
            )

        tables = self._get_tables(connection)

        missing_tables = self.required_tables - tables

        if missing_tables:
            raise RuntimeError(
                "Incompatible database schema. "
                f"Missing tables: "
                f"{', '.join(sorted(missing_tables))}"
            )

        self._validate_metadata(connection)

    def _initialize_metadata(
        self,
        connection: sqlite3.Connection,
    ) -> None:
        pass

    def _validate_metadata(
        self,
        connection: sqlite3.Connection,
    ) -> None:
        pass

    @staticmethod
    def _get_tables(
        connection: sqlite3.Connection,
    ) -> set[str]:

        rows = connection.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
        """).fetchall()

        return {
            row["name"]
            for row in rows
        }