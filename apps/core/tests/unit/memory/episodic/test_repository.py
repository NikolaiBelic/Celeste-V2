
import sqlite3

import pytest

from datetime import datetime, timedelta

from celeste.storage.database import Database
from celeste.users import UserRepository
from celeste.memory.episodic.repository import EpisodicRepository


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "episodic_test.db")
    db.initialize()
    return db


@pytest.fixture
def repository(database):
    return EpisodicRepository(database)


@pytest.fixture
def users(database):
    repository = UserRepository(database)

    nico = repository.create("Nico", is_admin=True)
    pablo = repository.create("Pablo")

    return nico, pablo


@pytest.fixture
def history(repository, users):
    nico, pablo = users

    m1 = repository.add_message(
        nico.id, "user", "Mi perra se llama Kenya."
    )

    m2 = repository.add_message(
        pablo.id, "user", "Estoy estudiando medicina."
    )

    m3 = repository.add_message(
        nico.id, "assistant", "Cuantos anos tiene?"
    )

    m4 = repository.add_message(
        pablo.id, "assistant", "En que curso estas?"
    )

    m5 = repository.add_message(
        nico.id, "user", "Tiene seis anos."
    )

    return m1, m2, m3, m4, m5


def test_add_user_message(repository, users):
    nico, _ = users

    message_id = repository.add_message(
        nico.id,
        "user",
        "Hola Celeste.",
    )

    assert message_id > 0

    message = repository.get_message(
        nico.id,
        message_id,
    )

    assert message["id"] == message_id
    assert message["users_id"] == nico.id
    assert message["role"] == "user"
    assert message["content"] == "Hola Celeste."


def test_add_assistant_message(repository, users):
    nico, _ = users

    message_id = repository.add_message(
        nico.id,
        "assistant",
        "Hola Nico.",
    )

    message = repository.get_message(
        nico.id,
        message_id,
    )

    assert message["role"] == "assistant"
    assert message["users_id"] == nico.id


def test_message_timestamp_is_utc(repository, users):
    nico, _ = users

    message_id = repository.add_message(
        nico.id, "user", "Hola."
    )

    message = repository.get_message(
        nico.id, message_id
    )

    timestamp = datetime.fromisoformat(
        message["created_at"]
    )

    assert timestamp.utcoffset() == timedelta(0)


def test_message_requires_existing_user(repository):
    with pytest.raises(sqlite3.IntegrityError):
        repository.add_message(
            999,
            "user",
            "Unknown user.",
        )


def test_invalid_message_role(repository, users):
    nico, _ = users

    with pytest.raises(sqlite3.IntegrityError):
        repository.add_message(
            nico.id,
            "system",
            "Invalid role.",
        )


def test_empty_history(repository, users):
    nico, _ = users

    assert repository.get_messages(nico.id) == []


def test_unknown_message(repository, users):
    nico, _ = users

    assert repository.get_message(
        nico.id, 999
    ) is None


def test_history_preserves_message_order(
    repository,
    users,
    history,
):
    nico, _ = users
    m1, _, m3, _, m5 = history

    messages = repository.get_messages(nico.id)

    assert [m["id"] for m in messages] == [
        m1,
        m3,
        m5,
    ]


def test_histories_are_isolated(
    repository,
    users,
    history,
):
    nico, pablo = users

    nico_messages = repository.get_messages(nico.id)
    pablo_messages = repository.get_messages(pablo.id)

    assert len(nico_messages) == 3
    assert len(pablo_messages) == 2

    assert all(
        m["users_id"] == nico.id
        for m in nico_messages
    )

    assert all(
        m["users_id"] == pablo.id
        for m in pablo_messages
    )


def test_cannot_retrieve_cross_user_message(
    repository,
    users,
    history,
):
    nico, pablo = users
    m1, m2, _, _, _ = history

    assert repository.get_message(
        pablo.id, m1
    ) is None

    assert repository.get_message(
        nico.id, m2
    ) is None


def test_recent_messages_preserve_order(
    repository,
    users,
    history,
):
    nico, _ = users
    _, _, m3, _, m5 = history

    messages = repository.get_recent_messages(
        nico.id,
        limit=2,
    )

    assert [m["id"] for m in messages] == [
        m3,
        m5,
    ]


def test_recent_messages_are_isolated(
    repository,
    users,
    history,
):
    _, pablo = users
    _, m2, _, m4, _ = history

    messages = repository.get_recent_messages(
        pablo.id,
        limit=20,
    )

    assert [m["id"] for m in messages] == [
        m2,
        m4,
    ]


def test_recent_messages_zero_limit(
    repository,
    users,
    history,
):
    nico, _ = users

    assert repository.get_recent_messages(
        nico.id,
        limit=0,
    ) == []


def test_recent_messages_negative_limit(
    repository,
    users,
):
    nico, _ = users

    with pytest.raises(
        ValueError,
        match="Message limit must be non-negative",
    ):
        repository.get_recent_messages(
            nico.id,
            limit=-1,
        )


def test_message_context_isolated_and_ordered(
    repository,
    users,
    history,
):
    nico, _ = users
    m1, _, m3, _, m5 = history

    context = repository.get_message_context(
        nico.id,
        m3,
    )

    assert [m["id"] for m in context] == [
        m1,
        m3,
        m5,
    ]


def test_context_respects_before_limit(
    repository,
    users,
    history,
):
    nico, _ = users
    _, _, m3, _, m5 = history

    context = repository.get_message_context(
        nico.id,
        m5,
        before=1,
        after=0,
    )

    assert [m["id"] for m in context] == [
        m3,
        m5,
    ]


def test_context_respects_after_limit(
    repository,
    users,
    history,
):
    nico, _ = users
    m1, _, m3, _, _ = history

    context = repository.get_message_context(
        nico.id,
        m1,
        before=0,
        after=1,
    )

    assert [m["id"] for m in context] == [
        m1,
        m3,
    ]


def test_context_zero_limits(
    repository,
    users,
    history,
):
    nico, _ = users
    _, _, m3, _, _ = history

    context = repository.get_message_context(
        nico.id,
        m3,
        before=0,
        after=0,
    )

    assert [m["id"] for m in context] == [m3]


@pytest.mark.parametrize(
    "before,after",
    [
        (-1, 0),
        (0, -1),
        (-1, -1),
    ],
)
def test_context_rejects_negative_limits(
    repository,
    users,
    history,
    before,
    after,
):
    nico, _ = users
    m1, _, _, _, _ = history

    with pytest.raises(
        ValueError,
        match="Context limits must be non-negative",
    ):
        repository.get_message_context(
            nico.id,
            m1,
            before=before,
            after=after,
        )


def test_cross_user_context_is_rejected(
    repository,
    users,
    history,
):
    nico, pablo = users
    m1, m2, _, _, _ = history

    assert repository.get_message_context(
        pablo.id, m1
    ) == []

    assert repository.get_message_context(
        nico.id, m2
    ) == []


def test_unknown_message_context(repository, users):
    nico, _ = users

    assert repository.get_message_context(
        nico.id, 999
    ) == []


def test_history_persists_between_instances(
    database,
    repository,
    users,
    history,
):
    nico, _ = users

    expected = repository.get_messages(nico.id)

    new_repository = EpisodicRepository(
        Database(database.path)
    )

    assert new_repository.get_messages(
        nico.id
    ) == expected


def test_message_preserves_original_content(
    repository,
    users,
):
    nico, _ = users

    content = "  Hola, Celeste.\n¿Cómo estás?  "

    message_id = repository.add_message(
        nico.id,
        "user",
        content,
    )

    message = repository.get_message(
        nico.id,
        message_id,
    )

    assert message["content"] == content


def test_message_content_is_stored_as_data(
    repository,
    users,
):
    nico, _ = users

    content = "'); DROP TABLE episodic_messages; --"

    message_id = repository.add_message(
        nico.id,
        "user",
        content,
    )

    assert repository.get_message(
        nico.id,
        message_id,
    )["content"] == content
