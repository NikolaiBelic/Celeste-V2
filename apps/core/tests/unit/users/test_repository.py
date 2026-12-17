
import pytest

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta

from celeste.storage.database import Database
from celeste.users import User, UserRepository


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "users_test.db")
    db.initialize()
    return db


@pytest.fixture
def repository(database):
    return UserRepository(database)


def test_create_user(repository):
    user = repository.create("Nico")

    assert isinstance(user, User)
    assert user.id > 0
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
    assert repository.get(999) is None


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
    assert repository.exists(999) is False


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
        Database(database.path)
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
