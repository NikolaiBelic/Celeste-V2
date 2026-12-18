import pytest

from celeste.memory.episodic.context_selector import ContextSelector


USER_ID = "00000000-0000-4000-8000-000000000001"


def make_message(message_id, role="user"):

    return {
        "id": message_id,
        "role": role,
        "content": f"Mensaje {message_id}",
        "created_at": "2026-12-14",
    }


def make_memory(message_id, context_ids):

    message = make_message(message_id)

    return {
        "message_id": message_id,
        "users_id": USER_ID,
        "role": message["role"],
        "content": message["content"],
        "created_at": message["created_at"],
        "score": 0.85,
        "context": [
            make_message(context_id)
            for context_id in context_ids
        ],
    }


def test_preserves_primary_memories():

    selector = ContextSelector()

    memories = [
        make_memory(3, []),
        make_memory(7, []),
    ]

    results = selector.select(memories)

    assert [row["message_id"] for row in results] == [3, 7]
    assert all(row["is_primary"] for row in results)


def test_includes_associated_context():

    selector = ContextSelector()

    results = selector.select([
        make_memory(3, [1, 2, 3, 4, 5]),
    ])

    assert [
        row["message_id"]
        for row in results
    ] == [1, 2, 3, 4, 5]


def test_distinguishes_primary_and_context():

    selector = ContextSelector()

    results = selector.select([
        make_memory(2, [1, 2, 3]),
    ])

    assert [
        row["is_primary"]
        for row in results
    ] == [False, True, False]


def test_removes_overlapping_context():

    selector = ContextSelector()

    results = selector.select([
        make_memory(3, [1, 2, 3, 4, 5]),
        make_memory(5, [3, 4, 5, 6, 7]),
    ])

    assert [
        row["message_id"]
        for row in results
    ] == [1, 2, 3, 4, 5, 6, 7]


def test_respects_context_limit():

    selector = ContextSelector(context_limit=2)

    results = selector.select([
        make_memory(3, [1, 2, 3, 4, 5]),
    ])

    assert len(results) == 3

    assert [
        row["message_id"]
        for row in results
    ] == [2, 3, 4]


def test_prioritizes_closest_messages():

    selector = ContextSelector(context_limit=1)

    results = selector.select([
        make_memory(3, [1, 2, 3, 4, 5]),
    ])

    assert [
        row["message_id"]
        for row in results
    ] == [2, 3]


def test_prioritizes_retrieval_rank():

    selector = ContextSelector(context_limit=1)

    results = selector.select([
        make_memory(10, [9, 10, 11]),
        make_memory(3, [2, 3, 4]),
    ])

    assert [
        row["message_id"]
        for row in results
    ] == [3, 9, 10]


def test_primary_memory_is_not_downgraded():

    selector = ContextSelector()

    results = selector.select([
        make_memory(3, [2, 3, 4]),
        make_memory(4, [3, 4, 5]),
    ])

    primary_ids = [
        row["message_id"]
        for row in results
        if row["is_primary"]
    ]

    assert primary_ids == [3, 4]


def test_zero_context_limit():

    selector = ContextSelector(context_limit=0)

    results = selector.select([
        make_memory(3, [1, 2, 3, 4, 5]),
        make_memory(7, [6, 7, 8]),
    ])

    assert [
        row["message_id"]
        for row in results
    ] == [3, 7]


def test_empty_memories():

    selector = ContextSelector()

    assert selector.select([]) == []


def test_missing_anchor_in_context():

    selector = ContextSelector()

    results = selector.select([
        make_memory(3, [1, 2, 4, 5]),
    ])

    assert [
        row["message_id"]
        for row in results
    ] == [3]


def test_preserves_metadata():

    selector = ContextSelector()

    memory = make_memory(3, [2, 3, 4])

    memory["context"][0]["role"] = "assistant"

    results = selector.select([memory])

    context = results[0]

    assert context["role"] == "assistant"
    assert context["users_id"] == USER_ID
    assert context["created_at"] == "2026-12-14"
    assert context["content"] == "Mensaje 2"


def test_invalid_context_limit():

    with pytest.raises(ValueError):

        ContextSelector(context_limit=-1)

def test_preserves_owner_in_all_selected_messages():

    selector = ContextSelector()

    results = selector.select([
        make_memory(3, [1, 2, 3, 4, 5]),
    ])

    assert len(results) == 5

    assert all(
        result["users_id"] == USER_ID
        for result in results
    )

    assert all(
        "conversation_id" not in result
        for result in results
    )


def test_rejects_memories_from_different_users():

    selector = ContextSelector()

    nico_memory = make_memory(3, [2, 3, 4])
    pablo_memory = make_memory(3, [2, 3, 4])

    pablo_memory["users_id"] = (
        "00000000-0000-4000-8000-000000000002"
    )

    with pytest.raises(
        ValueError,
        match="Cannot select context from different users",
    ):
        selector.select([
            nico_memory,
            pablo_memory,
        ])


def test_rejects_missing_memory_owner():

    selector = ContextSelector()

    memory = make_memory(3, [2, 3, 4])

    del memory["users_id"]

    with pytest.raises(
        ValueError,
        match="Memory owner is required",
    ):
        selector.select([memory])