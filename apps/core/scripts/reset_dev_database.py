
import sqlite3

from contextlib import closing
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from pathlib import Path

from celeste.config import load_settings
from celeste.storage.database import Database


def main() -> None:

    settings = load_settings()

    if not settings.is_dev:
        raise RuntimeError(
            "Database reset is only allowed in DEV"
        )

    path = settings.database_path

    if path.name != "celeste_test.db":
        raise RuntimeError(
            "Unexpected development database name"
        )

    if path.is_symlink() or path.resolve() != path:
        raise RuntimeError(
            "Database path must not use symbolic links"
        )

    print("=" * 60)
    print("CELESTE — DEV DATABASE RESET")
    print("=" * 60)
    print(f"Environment: {settings.environment.upper()}")
    print(f"Database: {path}")
    print()
    print("All development records will be replaced.")
    print("The previous database will be backed up.")
    print()

    confirmation = input(
        "Close Celeste and type RESET to continue: "
    ).strip()

    if confirmation != "RESET":
        print("Operation cancelled.")
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    for suffix in ("-wal", "-shm", "-journal"):
        if Path(f"{path}{suffix}").exists():
            raise RuntimeError(
                "Database has active or pending journal files. "
                "Close all database connections before resetting."
            )

    with TemporaryDirectory(
        dir=path.parent
    ) as directory:

        temporary_path = (
            Path(directory) / "new_database.db"
        )

        database = Database(temporary_path)
        database.initialize()

        with closing(database.connect()) as connection:

            integrity = connection.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]

            foreign_keys = connection.execute(
                "PRAGMA foreign_key_check"
            ).fetchall()

            if integrity != "ok" or foreign_keys:
                raise RuntimeError(
                    "New database failed integrity validation"
                )

        if path.exists():

            settings.backup_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            timestamp = datetime.now(
                timezone.utc
            ).strftime("%Y%m%d_%H%M%S_%f")

            backup_path = (
                settings.backup_dir
                / f"celeste_test_{timestamp}.db"
            )

            with (
                closing(sqlite3.connect(path)) as source,
                closing(sqlite3.connect(backup_path)) as target,
            ):
                source.backup(target)

            print(f"Backup created: {backup_path}")

        temporary_path.replace(path)

    print()
    print("Development database successfully initialized.")
    print(f"Database: {path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
