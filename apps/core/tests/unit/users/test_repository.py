
import pytest

from uuid import UUID, uuid4

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta

from celeste.storage.central import CentralDatabase
from celeste.users import User, UserRepository


@pytest.fixture
def database(tmp_path):
    db = CentralDatabase(tmp_path / "users_test.db")
    db.initialize()
    return db


@pytest.fixture
def repository(database):
    return UserRepository(database)


def test_create_user(repository):
    user = repository.create("Nico")

    assert isinstance(user, User)
    assert UUID(user.id).version == 4
    assert str(UUID(user.id)) == user.id
    assert user.display_name == "Nico"
    assert user.is_admin is False


def test_create_admin(repository):
    user = repository.create(
        "Nico",
        is_admin=True,
    )

    assert user.is_admin is True


def test_user_creation_timestamps(repository):
    user = repository.create("Nico")

    assert user.created_at == user.updated_at

    created_at = datetime.fromisoformat(
        user.created_at
    )

    assert created_at.utcoffset() == timedelta(0)


def test_get_existing_user(repository):
    created = repository.create("Nico")

    recovered = repository.get(created.id)

    assert recovered == created


def test_get_unknown_user(repository):
    assert repository.get(str(uuid4())) is None


def test_get_all_users(repository):
    first = repository.create("Nico")
    second = repository.create("Pablo")
    third = repository.create("Claudia")

    assert repository.get_all() == [
        first,
        second,
        third,
    ]


def test_get_all_empty_repository(repository):
    assert repository.get_all() == []


def test_count_empty_repository(repository):
    assert repository.count() == 0


def test_count_users(repository):
    repository.create("Nico")
    repository.create("Pablo")

    assert repository.count() == 2


def test_existing_user(repository):
    user = repository.create("Nico")

    assert repository.exists(user.id) is True


def test_unknown_user_does_not_exist(repository):
    assert repository.exists(str(uuid4())) is False


def test_users_have_independent_identifiers(repository):
    first = repository.create("Nico")
    second = repository.create("Pablo")

    assert first.id != second.id


def test_duplicate_display_names_are_allowed(repository):
    first = repository.create("Nico")
    second = repository.create("Nico")

    assert first.id != second.id
    assert first.display_name == second.display_name
    assert repository.count() == 2


def test_user_persists_between_repository_instances(
    database,
    repository,
):
    created = repository.create(
        "Nico",
        is_admin=True,
    )

    new_repository = UserRepository(
        CentralDatabase(database.path)
    )

    assert new_repository.get(created.id) == created


def test_user_model_is_immutable(repository):
    user = repository.create("Nico")

    with pytest.raises(FrozenInstanceError):
        user.display_name = "Pablo"


def test_display_name_supports_unicode(repository):
    user = repository.create("Álvaro Nicolás")

    recovered = repository.get(user.id)

    assert recovered.display_name == "Álvaro Nicolás"


def test_display_name_is_stored_as_data(repository):
    name = "Nico'); DROP TABLE users; --"

    user = repository.create(name)

    assert repository.get(user.id).display_name == name
    assert repository.count() == 1


def test_admin_flag_is_persisted(repository):
    admin = repository.create(
        "Nico",
        is_admin=True,
    )

    normal = repository.create("Pablo")

    assert repository.get(admin.id).is_admin is True
    assert repository.get(normal.id).is_admin is False

def test_user_creation_registers_memory_store(
    database,
    repository,
):
    from contextlib import closing

    user = repository.create("Nico")

    with closing(database.connect()) as connection:

        row = connection.execute("""
            SELECT *
            FROM user_memory_stores
            WHERE users_id = ?
        """, (user.id,)).fetchone()

    assert row is not None
    assert row["users_id"] == user.id
    assert row["status"] == "PROVISIONING"
    assert row["created_at"] == user.created_at
    assert row["updated_at"] == user.updated_at


def test_initial_admin_registers_memory_store(
    database,
    repository,
):
    from contextlib import closing

    user = repository.create_initial_admin("Nico")

    with closing(database.connect()) as connection:

        row = connection.execute("""
            SELECT *
            FROM user_memory_stores
            WHERE users_id = ?
        """, (user.id,)).fetchone()

    assert row is not None
    assert row["status"] == "PROVISIONING"


@pytest.mark.parametrize(
    "initial_admin",
    [False, True],
)
def test_user_creation_is_atomic(
    database,
    repository,
    initial_admin,
):
    import sqlite3

    from contextlib import closing

    with closing(database.connect()) as connection:

        connection.executescript("""
            CREATE TRIGGER reject_memory_store
            BEFORE INSERT ON user_memory_stores
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'Simulated provisioning failure'
                );
            END;
        """)

    with pytest.raises(
        sqlite3.IntegrityError,
        match="Simulated provisioning failure",
    ):

        if initial_admin:
            repository.create_initial_admin("Nico")
        else:
            repository.create("Nico")

    assert repository.count() == 0

    with closing(database.connect()) as connection:

        count = connection.execute("""
            SELECT COUNT(*)
            FROM user_memory_stores
        """).fetchone()[0]

    assert count == 0