from uuid import uuid4

import pytest

from celeste.memory.database import MemoryDatabase

from celeste.memory.episodic.repository import (
    EpisodicRepository,
)

from celeste.memory.episodic.embedding_repository import (
    EmbeddingRepository,
)

from celeste.memory.semantic.learning_repository import (
    LearningRepository,
)

from celeste.memory.inspection.episodic import (
    EpisodicInspector,
    MAX_PAGE_SIZE,
)


@pytest.fixture
def database(tmp_path):

    user_id = str(uuid4())

    database = MemoryDatabase(
        tmp_path / f"{user_id}.db",
        user_id,
    )

    database.create()

    return database


@pytest.fixture
def repository(database):

    return EpisodicRepository(database)


@pytest.fixture
def inspector(database):

    return EpisodicInspector(database)


def test_empty_memory(inspector, database):

    page = inspector.get_page()

    assert page.user_id == database.user_id
    assert page.total == 0
    assert page.messages == ()
    assert page.next_before_id is None


def test_returns_messages_in_descending_order(
    repository,
    inspector,
):

    first = repository.add_message(
        "user",
        "Hola Celeste.",
    )

    second = repository.add_message(
        "assistant",
        "Hola Nico.",
    )

    page = inspector.get_page()

    assert page.total == 2

    assert [
        message.id
        for message in page.messages
    ] == [second, first]


def test_preserves_original_content(
    repository,
    inspector,
):

    content = "Hola.\n\n**Texto original**"

    repository.add_message(
        "user",
        content,
    )

    entry = inspector.get_page().messages[0]

    assert entry.content == content
    assert entry.role == "user"
    assert entry.created_at


def test_pagination_without_duplicates(
    repository,
    inspector,
):

    ids = [
        repository.add_message(
            "user",
            f"Mensaje {index}",
        )
        for index in range(5)
    ]

    first = inspector.get_page(limit=2)

    second = inspector.get_page(
        limit=2,
        before_id=first.next_before_id,
    )

    third = inspector.get_page(
        limit=2,
        before_id=second.next_before_id,
    )

    combined = (
        first.messages
        + second.messages
        + third.messages
    )

    assert [
        entry.id for entry in combined
    ] == list(reversed(ids))

    assert first.total == 5
    assert second.total == 5
    assert third.total == 5
    assert third.next_before_id is None


def test_exact_page_size_has_no_next_cursor(
    repository,
    inspector,
):

    repository.add_message(
        "user",
        "Primer mensaje.",
    )

    repository.add_message(
        "assistant",
        "Segundo mensaje.",
    )

    page = inspector.get_page(limit=2)

    assert len(page.messages) == 2
    assert page.next_before_id is None


def test_pagination_ignores_newer_messages(
    repository,
    inspector,
):

    first_id = repository.add_message(
        "user",
        "Primer mensaje.",
    )

    repository.add_message(
        "assistant",
        "Segundo mensaje.",
    )

    first_page = inspector.get_page(limit=1)

    repository.add_message(
        "user",
        "Nuevo mensaje.",
    )

    next_page = inspector.get_page(
        limit=1,
        before_id=first_page.next_before_id,
    )

    assert next_page.messages[0].id == first_id


def test_filters_by_role(
    repository,
    inspector,
):

    first = repository.add_message(
        "user",
        "Pregunta.",
    )

    repository.add_message(
        "assistant",
        "Respuesta.",
    )

    last = repository.add_message(
        "user",
        "Otra pregunta.",
    )

    page = inspector.get_page(
        limit=1,
        role="user",
    )

    assert page.total == 2
    assert page.messages[0].id == last

    next_page = inspector.get_page(
        limit=1,
        role="user",
        before_id=page.next_before_id,
    )

    assert next_page.messages[0].id == first
    assert next_page.next_before_id is None


def test_message_without_embeddings(
    repository,
    inspector,
):

    repository.add_message(
        "user",
        "Mensaje sin indexar.",
    )

    entry = inspector.get_page().messages[0]

    assert entry.embeddings == ()


def test_returns_multiple_embedding_models(
    database,
    repository,
    inspector,
):

    message_id = repository.add_message(
        "user",
        "Mensaje indexado.",
    )

    embeddings = EmbeddingRepository(database)

    embeddings.save(
        message_id,
        "model-a",
        [0.1, 0.2],
    )

    embeddings.save(
        message_id,
        "model-b",
        [0.1, 0.2, 0.3],
    )

    entry = inspector.get_page().messages[0]

    assert len(entry.embeddings) == 2

    assert [
        embedding.model
        for embedding in entry.embeddings
    ] == ["model-a", "model-b"]

    assert [
        embedding.dimensions
        for embedding in entry.embeddings
    ] == [2, 3]


def test_message_without_learning_result(
    repository,
    inspector,
):

    repository.add_message(
        "user",
        "Mensaje sin aprendizaje registrado.",
    )

    entry = inspector.get_page().messages[0]

    assert entry.learning is None


def test_returns_learned_result(
    database,
    repository,
    inspector,
):

    message_id = repository.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    learning = LearningRepository(database)

    result = learning.record_result(
        message_id,
        "La perra del usuario se llama Kenya.",
    )

    entry = inspector.get_page().messages[0]

    assert entry.learning is not None

    assert entry.learning.outcome == "LEARNED"

    assert entry.learning.observation_id == (
        result["semantic_observations_id"]
    )

    assert entry.learning.processed_at == (
        result["processed_at"]
    )


def test_returns_skipped_result(
    database,
    repository,
    inspector,
):

    message_id = repository.add_message(
        "user",
        "Hola.",
    )

    learning = LearningRepository(database)

    learning.record_result(
        message_id,
        None,
    )

    entry = inspector.get_page().messages[0]

    assert entry.learning is not None
    assert entry.learning.outcome == "SKIPPED"
    assert entry.learning.observation_id is None


def test_assistant_message_has_no_learning(
    repository,
    inspector,
):

    repository.add_message(
        "assistant",
        "Hola Nico.",
    )

    entry = inspector.get_page().messages[0]

    assert entry.role == "assistant"
    assert entry.learning is None


def test_inspection_isolates_user_memories(
    tmp_path,
    repository,
    inspector,
):

    other_user_id = str(uuid4())

    other_database = MemoryDatabase(
        tmp_path / f"{other_user_id}.db",
        other_user_id,
    )

    other_database.create()

    other_repository = EpisodicRepository(
        other_database
    )

    repository.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    other_repository.add_message(
        "user",
        "Mi perro se llama Coco.",
    )

    page = inspector.get_page()

    assert page.total == 1

    assert page.messages[0].content == (
        "Mi perra se llama Kenya."
    )


def test_rejects_wrong_memory_owner(
    database,
):

    wrong_database = MemoryDatabase(
        database.path,
        str(uuid4()),
    )

    inspector = EpisodicInspector(
        wrong_database
    )

    with pytest.raises(RuntimeError):

        inspector.get_page()


@pytest.mark.parametrize(
    "limit",
    [
        0,
        -1,
        MAX_PAGE_SIZE + 1,
        True,
        1.5,
        "10",
    ],
)
def test_rejects_invalid_page_limit(
    inspector,
    limit,
):

    with pytest.raises(ValueError):

        inspector.get_page(limit=limit)

@pytest.mark.parametrize(
    "cursor",
    [
        0,
        -1,
        True,
        1.5,
        "10",
        2**63,
    ],
)
def test_rejects_invalid_cursor(
    inspector,
    cursor,
):

    with pytest.raises(ValueError):

        inspector.get_page(
            before_id=cursor,
        )

@pytest.mark.parametrize(
    "role",
    [
        "system",
        "",
        123,
    ],
)
def test_rejects_invalid_role(
    inspector,
    role,
):

    with pytest.raises(ValueError):

        inspector.get_page(role=role)