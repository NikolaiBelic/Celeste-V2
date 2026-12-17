import sqlite3

from uuid import uuid4
from contextlib import closing
from datetime import datetime, timezone

from celeste.storage.central import CentralDatabase
from celeste.users.models import User, UserSetupState


class UserRepository:

    def __init__(
        self,
        database: CentralDatabase,
    ) -> None:

        self.database = database

    def create(
        self,
        display_name: str,
        is_admin: bool = False,
    ) -> User:

        with closing(self.database.connect()) as connection:

            with connection:

                return self._insert_user(
                    connection,
                    display_name,
                    is_admin,
                )

    def get(self, user_id: str) -> User | None:

        with closing(self.database.connect()) as connection:

            row = connection.execute("""
                SELECT
                    id,
                    display_name,
                    is_admin,
                    created_at,
                    updated_at
                FROM users
                WHERE id = ?
            """, (user_id,)).fetchone()

        if row is None:
            return None

        return self._map_user(row)

    def get_all(self) -> list[User]:

        with closing(self.database.connect()) as connection:

            rows = connection.execute("""
                SELECT
                    id,
                    display_name,
                    is_admin,
                    created_at,
                    updated_at
                FROM users
                ORDER BY created_at ASC, id ASC
            """).fetchall()

        return [
            self._map_user(row)
            for row in rows
        ]

    def count(self) -> int:

        with closing(self.database.connect()) as connection:

            return connection.execute(
                "SELECT COUNT(*) FROM users"
            ).fetchone()[0]

    def exists(self, user_id: str) -> bool:

        with closing(self.database.connect()) as connection:

            row = connection.execute("""
                SELECT 1
                FROM users
                WHERE id = ?
            """, (user_id,)).fetchone()

        return row is not None

    def get_setup_state(self) -> UserSetupState:

        with closing(self.database.connect()) as connection:

            row = connection.execute("""
                SELECT
                    EXISTS (
                        SELECT 1
                        FROM users
                    ) AS has_users,

                    EXISTS (
                        SELECT 1
                        FROM users
                        WHERE is_admin = 1
                    ) AS has_admin
            """).fetchone()

        if not row["has_users"]:
            return UserSetupState.INITIAL_SETUP_REQUIRED

        if not row["has_admin"]:
            return UserSetupState.ADMIN_RECOVERY_REQUIRED

        return UserSetupState.READY

    def create_initial_admin(
        self,
        display_name: str,
    ) -> User:

        with closing(self.database.connect()) as connection:

            with connection:

                connection.execute("BEGIN IMMEDIATE")

                has_users = connection.execute("""
                    SELECT EXISTS (
                        SELECT 1
                        FROM users
                    )
                """).fetchone()[0]

                if has_users:
                    raise RuntimeError(
                        "Initial administrator setup "
                        "is no longer available"
                    )

                return self._insert_user(
                    connection,
                    display_name,
                    is_admin=True,
                )

    @staticmethod
    def _insert_user(
        connection: sqlite3.Connection,
        display_name: str,
        is_admin: bool,
    ) -> User:

        user_id = str(uuid4())

        now = datetime.now(timezone.utc).isoformat()

        connection.execute("""
            INSERT INTO users (
                id,
                display_name,
                is_admin,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            user_id,
            display_name,
            int(is_admin),
            now,
            now,
        ))

        connection.execute("""
            INSERT INTO user_memory_stores (
                users_id,
                status,
                created_at,
                updated_at
            )
            VALUES (?, 'PROVISIONING', ?, ?)
        """, (
            user_id,
            now,
            now,
        ))

        return User(
            id=user_id,
            display_name=display_name,
            is_admin=is_admin,
            created_at=now,
            updated_at=now,
        )

    @staticmethod
    def _map_user(row: sqlite3.Row) -> User:

        return User(
            id=row["id"],
            display_name=row["display_name"],
            is_admin=bool(row["is_admin"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )