from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from celeste.config import load_settings
from celeste.config.settings import Settings
from celeste.storage.central import CentralDatabase


JOURNAL_SUFFIXES = (
    "-wal",
    "-shm",
    "-journal",
)


def validate_paths(settings: Settings) -> None:

    if not settings.is_dev:
        raise RuntimeError(
            "Database reset is only allowed in DEV"
        )

    data_dir = settings.data_dir
    database_path = settings.database_path
    memory_dir = settings.memory_dir
    backup_dir = settings.backup_dir

    if (
        data_dir.name != "dev"
        or database_path != data_dir / "celeste_test.db"
        or memory_dir != data_dir / "memories"
        or backup_dir != data_dir / "backups"
    ):
        raise RuntimeError(
            "Unexpected development database paths"
        )

    for path in (
        data_dir,
        database_path,
        memory_dir,
        backup_dir,
    ):

        if (
            path.is_symlink()
            or path.is_junction()
            or path.resolve() != path
        ):
            raise RuntimeError(
                f"Unsafe database path: {path}"
            )

    if database_path.exists() and not database_path.is_file():
        raise RuntimeError(
            "Central database path is not a file"
        )

    for directory in (
        data_dir,
        memory_dir,
        backup_dir,
    ):

        if directory.exists() and not directory.is_dir():
            raise RuntimeError(
                f"Expected directory: {directory}"
            )


def validate_database_files(
    settings: Settings,
) -> None:

    for suffix in JOURNAL_SUFFIXES:

        journal = Path(
            f"{settings.database_path}{suffix}"
        )

        if journal.exists() or journal.is_symlink():

            raise RuntimeError(
                f"Pending database journal: {journal}"
            )

    if not settings.memory_dir.exists():
        return

    for path in settings.memory_dir.rglob("*"):

        if path.is_symlink() or path.is_junction():

            raise RuntimeError(
                f"Unsafe memory path: {path}"
            )

        if path.name.endswith(JOURNAL_SUFFIXES):

            raise RuntimeError(
                f"Pending memory journal: {path}"
            )


def initialize_new_database(path: Path) -> None:

    database = CentralDatabase(path)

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


def reset_development(
    settings: Settings,
) -> Path | None:

    validate_paths(settings)
    validate_database_files(settings)

    settings.data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    archive = None

    with TemporaryDirectory(
        dir=settings.data_dir
    ) as directory:

        temporary_path = (
            Path(directory) / "new_database.db"
        )

        initialize_new_database(
            temporary_path
        )

        sources = [
            path
            for path in (
                settings.memory_dir,
                settings.database_path,
            )
            if path.exists()
        ]

        if sources:

            timestamp = datetime.now(
                timezone.utc
            ).strftime("%Y%m%d_%H%M%S_%f")

            archive = (
                settings.backup_dir
                / f"reset_{timestamp}"
            )

            archive.mkdir(
                parents=True,
                exist_ok=False,
            )

        moved = []

        try:

            for source in sources:

                destination = archive / source.name

                source.rename(destination)

                moved.append(
                    (source, destination)
                )

            if settings.database_path.exists():

                raise RuntimeError(
                    "Central database unexpectedly exists"
                )

            temporary_path.rename(
                settings.database_path
            )

        except Exception:

            try:

                for source, destination in reversed(moved):

                    if source.exists():

                        raise RuntimeError(
                            f"Cannot restore existing path: {source}"
                        )

                    destination.rename(source)

            except Exception as recovery_error:

                raise RuntimeError(
                    "Automatic rollback failed. "
                    f"Archived databases: {archive}"
                ) from recovery_error

            raise

    return archive


def main() -> None:

    settings = load_settings()

    validate_paths(settings)
    validate_database_files(settings)

    print("=" * 60)
    print("CELESTE - DEV DATABASE RESET")
    print("=" * 60)
    print(f"Environment: {settings.environment.upper()}")
    print(f"Central database: {settings.database_path}")
    print(f"Individual memories: {settings.memory_dir}")
    print(f"Backup directory: {settings.backup_dir}")
    print()
    print("All development identities and memories will be reset.")
    print("Existing databases will be archived, not deleted.")
    print("Close every Celeste process before continuing.")
    print()

    confirmation = input(
        "Type RESET to continue: "
    ).strip()

    if confirmation != "RESET":

        print("Operation cancelled.")
        return

    archive = reset_development(settings)

    if archive is not None:

        print(f"\nPrevious databases archived at: {archive}")

    print("\nDevelopment database successfully initialized.")
    print(f"Central database: {settings.database_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()