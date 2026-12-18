import sqlite3

import pytest

from uuid import uuid4
from datetime import datetime, timedelta

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository


@pytest.fixture
def repositories(tmp_path):

    nico_id = str(uuid4())
    pablo_id = str(uuid4())

    nico_database = MemoryDatabase(
        tmp_path / f"{nico_id}.db",
        nico_id,
    )

    pablo_database = MemoryDatabase(
        tmp_path / f"{pablo_id}.db",
        pablo_id,
    )

    nico_database.create()
    pablo_database.create()

    return (
        EpisodicRepository(nico_database),
        EpisodicRepository(pablo_database),
    )


@pytest.fixture
def repository(repositories):

    return repositories[0]


@pytest.fixture
def history(repositories):

    nico, pablo = repositories

    m1 = nico.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    m2 = pablo.add_message(
        "user",
        "Estoy estudiando medicina.",
    )

    m3 = nico.add_message(
        "assistant",
        "Cuantos anos tiene?",
    )

    m4 = pablo.add_message(
        "assistant",
        "En que curso estas?",
    )

    m5 = nico.add_message(
        "user",
        "Tiene seis anos.",
    )

    return m1, m2, m3, m4, m5


def test_add_user_message(repository):

    message_id = repository.add_message(
        "user",
        "Hola Celeste.",
    )

    assert message_id > 0

    message = repository.get_message(message_id)

    assert message["id"] == message_id
    assert message["role"] == "user"
    assert message["content"] == "Hola Celeste."
    assert "users_id" not in message


def test_add_assistant_message(repository):

    message_id = repository.add_message(
        "assistant",
        "Hola Nico.",
    )

    message = repository.get_message(message_id)

    assert message["role"] == "assistant"
    assert message["content"] == "Hola Nico."


def test_message_timestamp_is_utc(repository):

    message_id = repository.add_message(
        "user",
        "Hola.",
    )

    message = repository.get_message(message_id)

    timestamp = datetime.fromisoformat(
        message["created_at"]
    )

    assert timestamp.utcoffset() == timedelta(0)


def test_invalid_message_role(repository):

    with pytest.raises(sqlite3.IntegrityError):

        repository.add_message(
            "system",
            "Invalid role.",
        )


def test_empty_history(repository):

    assert repository.get_messages() == []


def test_unknown_message(repository):

    assert repository.get_message(999) is None


def test_history_preserves_message_order(
    repository,
    history,
):

    m1, _, m3, _, m5 = history

    messages = repository.get_messages()

    assert [m["id"] for m in messages] == [
        m1,
        m3,
        m5,
    ]


def test_histories_are_isolated(
    repositories,
    history,
):

    nico, pablo = repositories

    assert [
        m["content"]
        for m in nico.get_messages()
    ] == [
        "Mi perra se llama Kenya.",
        "Cuantos anos tiene?",
        "Tiene seis anos.",
    ]

    assert [
        m["content"]
        for m in pablo.get_messages()
    ] == [
        "Estoy estudiando medicina.",
        "En que curso estas?",
    ]


def test_message_ids_are_local_to_memory(
    repositories,
    history,
):

    nico, pablo = repositories

    m1, m2, _, _, _ = history

    assert m1 == m2

    assert nico.get_message(m1)["content"] == (
        "Mi perra se llama Kenya."
    )

    assert pablo.get_message(m2)["content"] == (
        "Estoy estudiando medicina."
    )


def test_cannot_retrieve_message_from_other_memory(
    repositories,
    history,
):

    nico, pablo = repositories

    _, _, _, _, m5 = history

    assert nico.get_message(m5) is not None
    assert pablo.get_message(m5) is None


def test_recent_messages_preserve_order(
    repository,
    history,
):

    _, _, m3, _, m5 = history

    messages = repository.get_recent_messages(
        limit=2
    )

    assert [m["id"] for m in messages] == [
        m3,
        m5,
    ]


def test_recent_messages_are_isolated(
    repositories,
    history,
):

    _, pablo = repositories

    messages = pablo.get_recent_messages(
        limit=20
    )

    assert [m["content"] for m in messages] == [
        "Estoy estudiando medicina.",
        "En que curso estas?",
    ]


def test_recent_messages_zero_limit(
    repository,
    history,
):

    assert repository.get_recent_messages(
        limit=0
    ) == []


def test_recent_messages_negative_limit(
    repository,
):

    with pytest.raises(
        ValueError,
        match="Message limit must be non-negative",
    ):

        repository.get_recent_messages(
            limit=-1
        )


def test_message_context_isolated_and_ordered(
    repositories,
    history,
):

    nico, pablo = repositories

    _, _, m3, m4, _ = history

    nico_context = nico.get_message_context(m3)

    pablo_context = pablo.get_message_context(m4)

    assert [
        m["content"]
        for m in nico_context
    ] == [
        "Mi perra se llama Kenya.",
        "Cuantos anos tiene?",
        "Tiene seis anos.",
    ]

    assert [
        m["content"]
        for m in pablo_context
    ] == [
        "Estoy estudiando medicina.",
        "En que curso estas?",
    ]


def test_context_respects_before_limit(
    repository,
    history,
):

    _, _, m3, _, m5 = history

    context = repository.get_message_context(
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
    history,
):

    m1, _, m3, _, _ = history

    context = repository.get_message_context(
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
    history,
):

    _, _, m3, _, _ = history

    context = repository.get_message_context(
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
    history,
    before,
    after,
):

    m1, _, _, _, _ = history

    with pytest.raises(
        ValueError,
        match="Context limits must be non-negative",
    ):

        repository.get_message_context(
            m1,
            before=before,
            after=after,
        )


def test_cross_memory_context_is_not_returned(
    repositories,
    history,
):

    nico, pablo = repositories

    _, _, _, _, m5 = history

    assert nico.get_message_context(m5)

    assert pablo.get_message_context(m5) == []


def test_unknown_message_context(repository):

    assert repository.get_message_context(999) == []


def test_history_persists_between_instances(
    repository,
    history,
):

    expected = repository.get_messages()

    reopened = MemoryDatabase(
        repository.database.path,
        repository.database.user_id,
    )

    new_repository = EpisodicRepository(reopened)

    assert new_repository.get_messages() == expected


def test_message_preserves_original_content(
    repository,
):

    content = "  Hola, Celeste.\n¿Cómo estás?  "

    message_id = repository.add_message(
        "user",
        content,
    )

    message = repository.get_message(message_id)

    assert message["content"] == content


def test_message_content_is_stored_as_data(
    repository,
):

    content = "'); DROP TABLE episodic_messages; --"

    message_id = repository.add_message(
        "user",
        content,
    )

    assert repository.get_message(
        message_id
    )["content"] == content


def test_repository_rejects_wrong_memory_owner(
    repository,
    history,
):

    wrong_database = MemoryDatabase(
        repository.database.path,
        str(uuid4()),
    )

    wrong_repository = EpisodicRepository(
        wrong_database
    )

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):

        wrong_repository.get_messages()


def test_repository_does_not_recreate_missing_memory(
    repository,
):

    repository.database.path.unlink()

    with pytest.raises(sqlite3.OperationalError):

        repository.add_message(
            "user",
            "Hola.",
        )

    assert not repository.database.path.exists()