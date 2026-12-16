
import pytest

from celeste.storage.database import Database
from celeste.memory.episodic.repository import ConversationRepository


@pytest.fixture
def repository(tmp_path):

    database = Database(tmp_path / "test.db")
    database.initialize()

    return ConversationRepository(database)


@pytest.fixture
def conversation_messages(repository):

    conversation_id = repository.create()

    messages = [
        ("user", "Hoy he llevado a Kenya al veterinario."),
        ("assistant", "¿Qué te ha dicho el veterinario?"),
        ("user", "Que está perfectamente."),
        ("assistant", "Me alegro mucho."),
        ("user", "La semana que viene volveremos."),
    ]

    return [
        repository.add_message(
            conversation_id,
            role,
            content,
        )
        for role, content in messages
    ]


def test_retrieves_surrounding_messages(
    repository,
    conversation_messages,
):

    ids = conversation_messages

    results = repository.get_message_context(
        ids[2],
        before=1,
        after=1,
    )

    assert [row["id"] for row in results] == ids[1:4]


def test_default_context_window(
    repository,
    conversation_messages,
):

    ids = conversation_messages

    results = repository.get_message_context(ids[2])

    assert [row["id"] for row in results] == ids


def test_context_at_start_of_conversation(
    repository,
    conversation_messages,
):

    ids = conversation_messages

    results = repository.get_message_context(
        ids[0],
        before=2,
        after=2,
    )

    assert [row["id"] for row in results] == ids[:3]


def test_context_at_end_of_conversation(
    repository,
    conversation_messages,
):

    ids = conversation_messages

    results = repository.get_message_context(
        ids[-1],
        before=2,
        after=2,
    )

    assert [row["id"] for row in results] == ids[-3:]


def test_zero_context_returns_target(
    repository,
    conversation_messages,
):

    target = conversation_messages[2]

    results = repository.get_message_context(
        target,
        before=0,
        after=0,
    )

    assert [row["id"] for row in results] == [target]


def test_missing_message(repository):

    assert repository.get_message_context(9999) == []


def test_context_does_not_cross_conversations(repository):

    first = repository.create()
    second = repository.create()

    first_message = repository.add_message(
        first, "user", "Mensaje inicial"
    )

    repository.add_message(
        second, "user", "Otra conversación"
    )

    target = repository.add_message(
        first, "assistant", "Respuesta"
    )

    repository.add_message(
        second, "assistant", "Otra respuesta"
    )

    last_message = repository.add_message(
        first, "user", "Mensaje final"
    )

    results = repository.get_message_context(
        target,
        before=10,
        after=10,
    )

    assert [row["id"] for row in results] == [
        first_message,
        target,
        last_message,
    ]


def test_preserves_message_metadata(
    repository,
    conversation_messages,
):

    results = repository.get_message_context(
        conversation_messages[0],
        before=0,
        after=0,
    )

    message = results[0]

    assert message["role"] == "user"
    assert message["content"] == (
        "Hoy he llevado a Kenya al veterinario."
    )
    assert "created_at" in message
    assert "conversation_id" in message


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
