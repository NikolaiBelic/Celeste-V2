from unittest.mock import Mock

import pytest

from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.context_expander import ContextExpander


USER_ID = "00000000-0000-4000-8000-000000000001"


@pytest.fixture
def repository():
    repository = Mock(spec=EpisodicRepository)
    repository.database = Mock(user_id=USER_ID)
    return repository


@pytest.fixture
def expander(repository):
    return ContextExpander(repository)


def make_memory(message_id, content):
    return {
        "message_id": message_id,
        "role": "user",
        "content": content,
        "score": 0.85,
        "users_id": USER_ID,
        "created_at": "2026-12-14",
    }


def test_expands_memory(repository, expander):

    memory = make_memory(
        10,
        "He llevado a Kenya al veterinario.",
    )

    context = [
        {"id": 10, "role": "user", "content": memory["content"]},
        {"id": 11, "role": "assistant", "content": "¿Qué te ha dicho?"},
        {"id": 12, "role": "user", "content": "Que está perfectamente."},
    ]

    repository.get_message_context.return_value = context

    results = expander.expand([memory])

    assert len(results) == 1
    assert results[0]["context"] == context


def test_preserves_original_metadata(repository, expander):

    repository.get_message_context.return_value = []

    memory = make_memory(10, "Recuerdo original")

    result = expander.expand([memory])[0]

    for key, value in memory.items():
        assert result[key] == value


def test_expands_multiple_memories(repository, expander):

    repository.get_message_context.side_effect = [
        [{"id": 10}],
        [{"id": 20}],
    ]

    memories = [
        make_memory(10, "Primer recuerdo"),
        make_memory(20, "Segundo recuerdo"),
    ]

    results = expander.expand(memories)

    assert len(results) == 2
    assert results[0]["context"] == [{"id": 10}]
    assert results[1]["context"] == [{"id": 20}]


def test_default_context_window(repository, expander):

    repository.get_message_context.return_value = []

    expander.expand([make_memory(10, "Recuerdo")])

    repository.get_message_context.assert_called_once_with(
        10,
        before=2,
        after=2,
    )


def test_custom_context_window(repository):

    repository.get_message_context.return_value = []

    expander = ContextExpander(
        repository,
        before=3,
        after=1,
    )

    expander.expand([make_memory(10, "Recuerdo")])

    repository.get_message_context.assert_called_once_with(
        10,
        before=3,
        after=1,
    )


def test_empty_memories(repository, expander):

    assert expander.expand([]) == []

    repository.get_message_context.assert_not_called()


def test_missing_context(repository, expander):

    repository.get_message_context.return_value = []

    memory = make_memory(10, "Recuerdo sin contexto")

    results = expander.expand([memory])

    assert len(results) == 1
    assert results[0]["context"] == []
    assert results[0]["content"] == memory["content"]


def test_does_not_modify_original_memory(repository, expander):

    repository.get_message_context.return_value = [{"id": 10}]

    memory = make_memory(10, "Recuerdo")
    original = memory.copy()

    expander.expand([memory])

    assert memory == original
    assert "context" not in memory


def test_preserves_retrieval_order(repository, expander):

    repository.get_message_context.return_value = []

    memories = [
        make_memory(30, "Primer resultado"),
        make_memory(10, "Segundo resultado"),
        make_memory(20, "Tercer resultado"),
    ]

    results = expander.expand(memories)

    assert [
        result["message_id"]
        for result in results
    ] == [30, 10, 20]


@pytest.mark.parametrize(
    "before, after",
    [
        (-1, 2),
        (2, -1),
    ],
)
def test_invalid_context_limits(repository, before, after):

    with pytest.raises(ValueError):

        ContextExpander(
            repository,
            before=before,
            after=after,
        )

def test_rejects_foreign_memory(repository, expander):

    memory = make_memory(10, "Recuerdo de Pablo")

    memory["users_id"] = (
        "00000000-0000-4000-8000-000000000002"
    )

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):
        expander.expand([memory])

    repository.get_message_context.assert_not_called()


def test_rejects_memory_without_owner(repository, expander):

    memory = make_memory(10, "Recuerdo sin propietario")

    del memory["users_id"]

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):
        expander.expand([memory])

    repository.get_message_context.assert_not_called()


def test_validates_all_memories_before_expanding(
    repository,
    expander,
):

    valid = make_memory(10, "Recuerdo de Nico")
    foreign = make_memory(20, "Recuerdo de Pablo")

    foreign["users_id"] = (
        "00000000-0000-4000-8000-000000000002"
    )

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):
        expander.expand([valid, foreign])

    repository.get_message_context.assert_not_called()