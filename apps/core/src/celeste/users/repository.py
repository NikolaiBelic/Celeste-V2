
import sqlite3

from contextlib import closing
from datetime import datetime, timezone

from celeste.storage.database import Database
from celeste.users.models import User, UserSetupState


class UserRepository:

    def __init__(self, database: Database) -> None:
        self.database = database

    def create(
        self,
        display_name: str,
        is_admin: bool = False,
    ) -> User:

        now = datetime.now(timezone.utc).isoformat()

        with closing(self.database.connect()) as connection:

            cursor = connection.execute(
                """
                INSERT INTO users (
                    display_name,
                    is_admin,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    display_name,
                    int(is_admin),
                    now,
                    now,
                ),
            )

            user_id = cursor.lastrowid

            connection.commit()

        return User(
            id=user_id,
            display_name=display_name,
            is_admin=is_admin,
            created_at=now,
            updated_at=now,
        )

    def get(self, user_id: int) -> User | None:

        with closing(self.database.connect()) as connection:

            row = connection.execute(
                """
                SELECT
                    id,
                    display_name,
                    is_admin,
                    created_at,
                    updated_at
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()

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
                ORDER BY id ASC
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

    def exists(self, user_id: int) -> bool:

        with closing(self.database.connect()) as connection:

            row = connection.execute(
                """
                SELECT 1
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()

        return row is not None

    @staticmethod
    def _map_user(row: sqlite3.Row) -> User:

        return User(
            id=row["id"],
            display_name=row["display_name"],
            is_admin=bool(row["is_admin"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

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

        now = datetime.now(timezone.utc).isoformat()

        with closing(self.database.connect()) as connection:

            connection.execute("BEGIN IMMEDIATE")

            try:

                has_users = connection.execute("""
                    SELECT EXISTS (
                        SELECT 1 FROM users
                    )
                """).fetchone()[0]

                if has_users:
                    raise RuntimeError(
                        "Initial administrator setup "
                        "is no longer available"
                    )

                cursor = connection.execute(
                    """
                    INSERT INTO users (
                        display_name,
                        is_admin,
                        created_at,
                        updated_at
                    )
                    VALUES (?, 1, ?, ?)
                    """,
                    (
                        display_name,
                        now,
                        now,
                    ),
                )

                user_id = cursor.lastrowid

                connection.commit()

            except Exception:
                connection.rollback()
                raise

        return User(
            id=user_id,
            display_name=display_name,
            is_admin=True,
            created_at=now,
            updated_at=now,
        )
