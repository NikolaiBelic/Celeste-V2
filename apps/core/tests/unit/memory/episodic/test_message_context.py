from uuid import uuid4

import pytest

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository


@pytest.fixture
def repository(tmp_path):

    database = MemoryDatabase(
        tmp_path / "test.db",
        str(uuid4()),
    )

    database.create()

    return EpisodicRepository(database)


@pytest.fixture
def message_ids(repository):

    messages = [
        ("user", "Hoy he llevado a Kenya al veterinario."),
        ("assistant", "¿Qué te ha dicho el veterinario?"),
        ("user", "Que está perfectamente."),
        ("assistant", "Me alegro mucho."),
        ("user", "La semana que viene volveremos."),
    ]

    return [
        repository.add_message(role, content)
        for role, content in messages
    ]


def test_retrieves_surrounding_messages(
    repository,
    message_ids,
):

    results = repository.get_message_context(
        message_ids[2],
        before=1,
        after=1,
    )

    assert [
        row["id"] for row in results
    ] == message_ids[1:4]


def test_default_context_window(
    repository,
    message_ids,
):

    results = repository.get_message_context(
        message_ids[2]
    )

    assert [
        row["id"] for row in results
    ] == message_ids


def test_context_at_start_of_memory(
    repository,
    message_ids,
):

    results = repository.get_message_context(
        message_ids[0],
        before=2,
        after=2,
    )

    assert [
        row["id"] for row in results
    ] == message_ids[:3]


def test_context_at_end_of_memory(
    repository,
    message_ids,
):

    results = repository.get_message_context(
        message_ids[-1],
        before=2,
        after=2,
    )

    assert [
        row["id"] for row in results
    ] == message_ids[-3:]


def test_zero_context_returns_target(
    repository,
    message_ids,
):

    target = message_ids[2]

    results = repository.get_message_context(
        target,
        before=0,
        after=0,
    )

    assert [
        row["id"] for row in results
    ] == [target]


def test_missing_message(repository):

    assert repository.get_message_context(9999) == []


def test_context_does_not_cross_memories(
    repository,
    tmp_path,
):

    pablo_database = MemoryDatabase(
        tmp_path / "pablo.db",
        str(uuid4()),
    )

    pablo_database.create()

    pablo_repository = EpisodicRepository(
        pablo_database
    )

    first_message = repository.add_message(
        "user", "Mensaje inicial de Nico"
    )

    pablo_first = pablo_repository.add_message(
        "user", "Mensaje inicial de Pablo"
    )

    target = repository.add_message(
        "assistant", "Respuesta a Nico"
    )

    pablo_target = pablo_repository.add_message(
        "assistant", "Respuesta a Pablo"
    )

    last_message = repository.add_message(
        "user", "Mensaje final de Nico"
    )

    assert first_message == pablo_first
    assert target == pablo_target

    results = repository.get_message_context(
        target,
        before=10,
        after=10,
    )

    assert [
        row["id"] for row in results
    ] == [
        first_message,
        target,
        last_message,
    ]

    assert [
        row["content"] for row in results
    ] == [
        "Mensaje inicial de Nico",
        "Respuesta a Nico",
        "Mensaje final de Nico",
    ]

    pablo_results = pablo_repository.get_message_context(
        pablo_target,
        before=10,
        after=10,
    )

    assert [
        row["content"] for row in pablo_results
    ] == [
        "Mensaje inicial de Pablo",
        "Respuesta a Pablo",
    ]


def test_preserves_message_metadata(
    repository,
    message_ids,
):

    results = repository.get_message_context(
        message_ids[0],
        before=0,
        after=0,
    )

    message = results[0]

    assert message["id"] == message_ids[0]
    assert message["role"] == "user"

    assert message["content"] == (
        "Hoy he llevado a Kenya al veterinario."
    )

    assert "created_at" in message
    assert "conversation_id" not in message
    assert "users_id" not in message


@pytest.mark.parametrize(
    "before, after",
    [
        (-1, 2),
        (2, -1),
    ],
)
def test_invalid_context_limits(
    repository,
    before,
    after,
):

    with pytest.raises(ValueError):

        repository.get_message_context(
            1,
            before=before,
            after=after,
        )