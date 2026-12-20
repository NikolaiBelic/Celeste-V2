from uuid import uuid4

import pytest

from celeste.memory.database import MemoryDatabase

from celeste.memory.episodic.repository import (
    EpisodicRepository,
)

from celeste.memory.semantic.repository import (
    SemanticRepository,
)

from celeste.memory.semantic.embedding_repository import (
    SemanticEmbeddingRepository,
)

from celeste.memory.semantic.learning_repository import (
    LearningRepository,
)

from celeste.memory.inspection.semantic import (
    SemanticInspector,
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
def inspector(database):

    return SemanticInspector(database)


def test_empty_semantic_memory(
    database,
    inspector,
):

    page = inspector.get_page()

    assert page.user_id == database.user_id
    assert page.total == 0
    assert page.observations == ()
    assert page.next_before_id is None


def test_preserves_observation_content(
    database,
    inspector,
):

    repository = SemanticRepository(database)

    observation_id = repository.add_observation(
        "El usuario se llama Álvaro."
    )

    entry = inspector.get_page().observations[0]

    assert entry.id == observation_id

    assert entry.content == (
        "El usuario se llama Álvaro."
    )

    assert entry.created_at
    assert entry.evidence_count == 0
    assert entry.learning_source is None


def test_observation_pagination(
    database,
    inspector,
):

    repository = SemanticRepository(database)

    ids = [
        repository.add_observation(
            f"Observación {index}"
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

    entries = (
        first.observations
        + second.observations
        + third.observations
    )

    assert [
        entry.id for entry in entries
    ] == list(reversed(ids))

    assert first.total == 5
    assert second.total == 5
    assert third.total == 5

    assert third.next_before_id is None


def test_returns_embedding_metadata(
    database,
    inspector,
):

    repository = SemanticRepository(database)

    observation_id = repository.add_observation(
        "Al usuario le gusta Zafón."
    )

    embeddings = SemanticEmbeddingRepository(
        database
    )

    embeddings.save(
        observation_id,
        "model-a",
        [0.1, 0.2],
    )

    embeddings.save(
        observation_id,
        "model-b",
        [0.1, 0.2, 0.3],
    )

    entry = inspector.get_page().observations[0]

    assert [
        embedding.model
        for embedding in entry.embeddings
    ] == ["model-a", "model-b"]

    assert [
        embedding.dimensions
        for embedding in entry.embeddings
    ] == [2, 3]


def test_observation_without_embeddings(
    database,
    inspector,
):

    SemanticRepository(database).add_observation(
        "Observación sin indexar."
    )

    entry = inspector.get_page().observations[0]

    assert entry.embeddings == ()


def test_returns_learning_source(
    database,
    inspector,
):

    episodic = EpisodicRepository(database)

    message_id = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    result = LearningRepository(database).record_result(
        message_id,
        "La perra del usuario se llama Kenya.",
    )

    entry = inspector.get_page().observations[0]

    assert entry.id == (
        result["semantic_observations_id"]
    )

    assert entry.evidence_count == 1

    assert entry.learning_source is not None

    assert entry.learning_source.message_id == (
        message_id
    )

    assert entry.learning_source.processed_at == (
        result["processed_at"]
    )


def test_returns_evidence_count(
    database,
    inspector,
):

    episodic = EpisodicRepository(database)

    ids = [
        episodic.add_message(
            "user",
            f"Mensaje {index}",
        )
        for index in range(3)
    ]

    SemanticRepository(database).add_observation(
        "Observación respaldada.",
        evidence_message_ids=ids,
    )

    entry = inspector.get_page().observations[0]

    assert entry.evidence_count == 3


def test_evidence_preserves_original_content(
    database,
    inspector,
):

    episodic = EpisodicRepository(database)

    content = "Mi perra se llama **Kenya**."

    message_id = episodic.add_message(
        "user",
        content,
    )

    observation_id = SemanticRepository(
        database
    ).add_observation(
        "La perra se llama Kenya.",
        evidence_message_ids=[message_id],
    )

    page = inspector.get_evidence_page(
        observation_id
    )

    assert page.user_id == database.user_id
    assert page.observation_id == observation_id
    assert page.total == 1

    entry = page.messages[0]

    assert entry.id == message_id
    assert entry.content == content
    assert entry.role == "user"


def test_evidence_pagination(
    database,
    inspector,
):

    episodic = EpisodicRepository(database)

    ids = [
        episodic.add_message(
            "user",
            f"Evidencia {index}",
        )
        for index in range(5)
    ]

    observation_id = SemanticRepository(
        database
    ).add_observation(
        "Observación acumulativa.",
        evidence_message_ids=ids,
    )

    first = inspector.get_evidence_page(
        observation_id,
        limit=2,
    )

    second = inspector.get_evidence_page(
        observation_id,
        limit=2,
        after_id=first.next_after_id,
    )

    third = inspector.get_evidence_page(
        observation_id,
        limit=2,
        after_id=second.next_after_id,
    )

    messages = (
        first.messages
        + second.messages
        + third.messages
    )

    assert [
        message.id for message in messages
    ] == ids

    assert first.total == 5
    assert second.total == 5
    assert third.total == 5

    assert third.next_after_id is None


def test_evidences_are_scoped_to_observation(
    database,
    inspector,
):

    episodic = EpisodicRepository(database)

    first = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    second = episodic.add_message(
        "user",
        "Me gusta Zafón.",
    )

    semantic = SemanticRepository(database)

    observation_id = semantic.add_observation(
        "El usuario tiene una perra.",
        evidence_message_ids=[first],
    )

    semantic.add_observation(
        "Le gusta leer.",
        evidence_message_ids=[second],
    )

    page = inspector.get_evidence_page(
        observation_id
    )

    assert page.total == 1
    assert page.messages[0].id == first


def test_observation_without_evidence(
    database,
    inspector,
):

    observation_id = SemanticRepository(
        database
    ).add_observation(
        "Observación sin evidencias."
    )

    page = inspector.get_evidence_page(
        observation_id
    )

    assert page.total == 0
    assert page.messages == ()
    assert page.next_after_id is None


def test_unknown_observation(
    inspector,
):

    with pytest.raises(
        LookupError,
        match="Observation not found",
    ):

        inspector.get_evidence_page(999)


def test_rejects_wrong_memory_owner(
    database,
):

    wrong_database = MemoryDatabase(
        database.path,
        str(uuid4()),
    )

    inspector = SemanticInspector(
        wrong_database
    )

    with pytest.raises(RuntimeError):

        inspector.get_page()


@pytest.mark.parametrize(
    "limit",
    [0, -1, 201, True, 1.5, "10"],
)
def test_rejects_invalid_limit(
    inspector,
    limit,
):

    with pytest.raises(ValueError):

        inspector.get_page(limit=limit)

    with pytest.raises(ValueError):

        inspector.get_evidence_page(
            1,
            limit=limit,
        )


@pytest.mark.parametrize(
    "cursor",
    [0, -1, True, 1.5, "10", 2**63],
)
def test_rejects_invalid_cursor(
    inspector,
    cursor,
):

    with pytest.raises(ValueError):

        inspector.get_page(
            before_id=cursor,
        )

    with pytest.raises(ValueError):

        inspector.get_evidence_page(
            1,
            after_id=cursor,
        )


@pytest.mark.parametrize(
    "observation_id",
    [0, -1, True, 1.5, "10", 2**63, None],
)
def test_rejects_invalid_observation_id(
    inspector,
    observation_id,
):

    with pytest.raises(ValueError):

        inspector.get_evidence_page(
            observation_id
        )