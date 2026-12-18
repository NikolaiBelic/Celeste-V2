import pytest

from uuid import uuid4
from contextlib import closing

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository


@pytest.fixture
def databases(tmp_path):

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

    return nico_database, pablo_database


@pytest.fixture
def database(databases):

    return databases[0]


@pytest.fixture
def repositories(databases):

    return (
        EmbeddingRepository(databases[0]),
        EmbeddingRepository(databases[1]),
    )


@pytest.fixture
def repository(repositories):

    return repositories[0]


@pytest.fixture
def messages(databases):

    nico = EpisodicRepository(databases[0])
    pablo = EpisodicRepository(databases[1])

    nico_message = nico.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    pablo_message = pablo.add_message(
        "user",
        "Estoy estudiando medicina.",
    )

    return nico_message, pablo_message


def test_save_and_retrieve_embedding(
    repository,
    messages,
):

    message_id, _ = messages

    vector = [0.1, 0.2, 0.3]

    repository.save(
        message_id, "bge-m3", vector
    )

    stored = repository.get(
        message_id, "bge-m3"
    )

    assert stored == pytest.approx(vector)


def test_missing_embedding(repository, messages):

    message_id, _ = messages

    assert repository.get(
        message_id, "bge-m3"
    ) is None


def test_update_existing_embedding(
    repository,
    messages,
):

    message_id, _ = messages

    repository.save(
        message_id, "bge-m3", [0.1, 0.2]
    )

    repository.save(
        message_id, "bge-m3", [0.3, 0.4]
    )

    assert repository.get(
        message_id, "bge-m3"
    ) == pytest.approx([0.3, 0.4])


def test_embeddings_are_isolated_by_model(
    repository,
    messages,
):

    message_id, _ = messages

    repository.save(
        message_id, "model-a", [0.1, 0.2]
    )

    repository.save(
        message_id, "model-b", [0.3, 0.4]
    )

    assert repository.get(
        message_id, "model-a"
    ) == pytest.approx([0.1, 0.2])

    assert repository.get(
        message_id, "model-b"
    ) == pytest.approx([0.3, 0.4])


def test_empty_embedding_is_rejected(
    repository,
    messages,
):

    message_id, _ = messages

    with pytest.raises(
        ValueError,
        match="Embedding cannot be empty",
    ):

        repository.save(
            message_id, "bge-m3", []
        )


def test_embedding_survives_reopening(
    database,
    repository,
    messages,
):

    message_id, _ = messages

    repository.save(
        message_id, "bge-m3", [0.1, 0.2]
    )

    reopened_database = MemoryDatabase(
        database.path,
        database.user_id,
    )

    reopened_repository = EmbeddingRepository(
        reopened_database
    )

    assert reopened_repository.get(
        message_id, "bge-m3"
    ) == pytest.approx([0.1, 0.2])


def test_embeddings_are_isolated_by_memory(
    repositories,
    messages,
):

    nico, pablo = repositories
    nico_message, pablo_message = messages

    assert nico_message == pablo_message

    nico.save(
        nico_message,
        "bge-m3",
        [0.1, 0.2],
    )

    assert pablo.get(
        pablo_message, "bge-m3"
    ) is None

    pablo.save(
        pablo_message,
        "bge-m3",
        [0.3, 0.4],
    )

    assert nico.get(
        nico_message, "bge-m3"
    ) == pytest.approx([0.1, 0.2])

    assert pablo.get(
        pablo_message, "bge-m3"
    ) == pytest.approx([0.3, 0.4])


def test_cannot_create_embedding_for_message_missing_locally(
    databases,
    repositories,
    messages,
):

    nico, pablo = repositories

    pablo_messages = EpisodicRepository(
        databases[1]
    )

    message_id = pablo_messages.add_message(
        "user",
        "Estoy en segundo curso.",
    )

    assert EpisodicRepository(
        databases[0]
    ).get_message(message_id) is None

    with pytest.raises(
        ValueError,
        match="Message not found",
    ):

        nico.save(
            message_id,
            "bge-m3",
            [0.1, 0.2],
        )

    assert pablo.get(
        message_id, "bge-m3"
    ) is None


def test_updating_embedding_does_not_affect_other_memory(
    repositories,
    messages,
):

    nico, pablo = repositories
    nico_message, pablo_message = messages

    assert nico_message == pablo_message

    nico.save(
        nico_message,
        "bge-m3",
        [0.1, 0.2],
    )

    pablo.save(
        pablo_message,
        "bge-m3",
        [0.3, 0.4],
    )

    pablo.save(
        pablo_message,
        "bge-m3",
        [0.9, 0.9],
    )

    assert nico.get(
        nico_message, "bge-m3"
    ) == pytest.approx([0.1, 0.2])

    assert pablo.get(
        pablo_message, "bge-m3"
    ) == pytest.approx([0.9, 0.9])


def test_cannot_save_embedding_for_unknown_message(
    repository,
):

    with pytest.raises(
        ValueError,
        match="Message not found",
    ):

        repository.save(
            999,
            "bge-m3",
            [0.1, 0.2],
        )


def test_unknown_message_returns_none(repository):

    assert repository.get(
        999, "bge-m3"
    ) is None


def test_wrong_owner_cannot_access_embedding(
    database,
    repository,
    messages,
):

    message_id, _ = messages

    repository.save(
        message_id,
        "bge-m3",
        [0.1, 0.2],
    )

    wrong_repository = EmbeddingRepository(
        MemoryDatabase(
            database.path,
            str(uuid4()),
        )
    )

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):

        wrong_repository.get(
            message_id,
            "bge-m3",
        )

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):

        wrong_repository.save(
            message_id,
            "bge-m3",
            [0.9, 0.9],
        )

    assert repository.get(
        message_id, "bge-m3"
    ) == pytest.approx([0.1, 0.2])


def test_embedding_can_change_dimensions(
    repository,
    messages,
):

    message_id, _ = messages

    repository.save(
        message_id, "bge-m3", [0.1, 0.2]
    )

    repository.save(
        message_id, "bge-m3", [0.3, 0.4, 0.5]
    )

    assert repository.get(
        message_id, "bge-m3"
    ) == pytest.approx([0.3, 0.4, 0.5])


def test_embedding_is_stored_as_float32(
    database,
    repository,
    messages,
):

    message_id, _ = messages

    repository.save(
        message_id,
        "bge-m3",
        [0.1, 0.2, 0.3],
    )

    with closing(database.connect()) as connection:

        row = connection.execute("""
            SELECT
                dimensions,
                length(vector) AS vector_size,
                typeof(vector) AS vector_type
            FROM episodic_embeddings
            WHERE episodic_messages_id = ?
        """, (message_id,)).fetchone()

    assert row["dimensions"] == 3
    assert row["vector_size"] == 12
    assert row["vector_type"] == "blob"


def test_embedding_is_deleted_with_message(
    database,
    repository,
    messages,
):

    message_id, _ = messages

    repository.save(
        message_id,
        "bge-m3",
        [0.1, 0.2],
    )

    with closing(database.connect()) as connection:

        connection.execute("""
            DELETE FROM episodic_messages
            WHERE id = ?
        """, (message_id,))

        connection.commit()

    assert repository.get(
        message_id, "bge-m3"
    ) is None