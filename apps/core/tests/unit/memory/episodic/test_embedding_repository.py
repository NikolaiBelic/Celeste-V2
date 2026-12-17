
import pytest

from celeste.storage.database import Database
from celeste.users import UserRepository
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()

    return db


@pytest.fixture
def repository(database):
    return EmbeddingRepository(database)


@pytest.fixture
def users(database):
    repository = UserRepository(database)

    nico = repository.create("Nico", is_admin=True)
    pablo = repository.create("Pablo")

    return nico, pablo


@pytest.fixture
def messages(database, users):
    nico, pablo = users

    repository = EpisodicRepository(database)

    nico_message = repository.add_message(
        nico.id,
        "user",
        "Mi perra se llama Kenya.",
    )

    pablo_message = repository.add_message(
        pablo.id,
        "user",
        "Estoy estudiando medicina.",
    )

    return nico_message, pablo_message


def test_save_and_retrieve_embedding(
    repository,
    users,
    messages,
):
    nico, _ = users
    message_id, _ = messages

    vector = [0.1, 0.2, 0.3]

    repository.save(
        nico.id, message_id, "bge-m3", vector
    )

    stored = repository.get(
        nico.id, message_id, "bge-m3"
    )

    assert stored == pytest.approx(vector)


def test_missing_embedding(repository, users, messages):
    nico, _ = users
    message_id, _ = messages

    assert repository.get(
        nico.id, message_id, "bge-m3"
    ) is None


def test_update_existing_embedding(
    repository,
    users,
    messages,
):
    nico, _ = users
    message_id, _ = messages

    repository.save(
        nico.id, message_id, "bge-m3", [0.1, 0.2]
    )

    repository.save(
        nico.id, message_id, "bge-m3", [0.3, 0.4]
    )

    stored = repository.get(
        nico.id, message_id, "bge-m3"
    )

    assert stored == pytest.approx([0.3, 0.4])


def test_embeddings_are_isolated_by_model(
    repository,
    users,
    messages,
):
    nico, _ = users
    message_id, _ = messages

    repository.save(
        nico.id, message_id, "model-a", [0.1, 0.2]
    )

    repository.save(
        nico.id, message_id, "model-b", [0.3, 0.4]
    )

    assert repository.get(
        nico.id, message_id, "model-a"
    ) == pytest.approx([0.1, 0.2])

    assert repository.get(
        nico.id, message_id, "model-b"
    ) == pytest.approx([0.3, 0.4])


def test_empty_embedding_is_rejected(
    repository,
    users,
    messages,
):
    nico, _ = users
    message_id, _ = messages

    with pytest.raises(
        ValueError,
        match="Embedding cannot be empty",
    ):
        repository.save(
            nico.id, message_id, "bge-m3", []
        )


def test_embedding_survives_reopening(
    database,
    repository,
    users,
    messages,
):
    nico, _ = users
    message_id, _ = messages

    repository.save(
        nico.id, message_id, "bge-m3", [0.1, 0.2]
    )

    reopened_repository = EmbeddingRepository(
        Database(database.path)
    )

    stored = reopened_repository.get(
        nico.id, message_id, "bge-m3"
    )

    assert stored == pytest.approx([0.1, 0.2])


def test_embeddings_are_isolated_by_user(
    repository,
    users,
    messages,
):
    nico, pablo = users
    nico_message, pablo_message = messages

    repository.save(
        nico.id, nico_message, "bge-m3", [0.1, 0.2]
    )

    repository.save(
        pablo.id, pablo_message, "bge-m3", [0.3, 0.4]
    )

    assert repository.get(
        nico.id, nico_message, "bge-m3"
    ) == pytest.approx([0.1, 0.2])

    assert repository.get(
        pablo.id, pablo_message, "bge-m3"
    ) == pytest.approx([0.3, 0.4])

    assert repository.get(
        nico.id, pablo_message, "bge-m3"
    ) is None

    assert repository.get(
        pablo.id, nico_message, "bge-m3"
    ) is None


def test_cannot_create_cross_user_embedding(
    repository,
    users,
    messages,
):
    nico, pablo = users
    _, pablo_message = messages

    with pytest.raises(
        ValueError,
        match="Message not found for this user",
    ):
        repository.save(
            nico.id,
            pablo_message,
            "bge-m3",
            [0.1, 0.2],
        )

    assert repository.get(
        pablo.id, pablo_message, "bge-m3"
    ) is None


def test_cannot_overwrite_cross_user_embedding(
    repository,
    users,
    messages,
):
    nico, pablo = users
    nico_message, _ = messages

    repository.save(
        nico.id,
        nico_message,
        "bge-m3",
        [0.1, 0.2],
    )

    with pytest.raises(
        ValueError,
        match="Message not found for this user",
    ):
        repository.save(
            pablo.id,
            nico_message,
            "bge-m3",
            [0.9, 0.9],
        )

    assert repository.get(
        nico.id, nico_message, "bge-m3"
    ) == pytest.approx([0.1, 0.2])


def test_cannot_save_embedding_for_unknown_message(
    repository,
    users,
):
    nico, _ = users

    with pytest.raises(
        ValueError,
        match="Message not found for this user",
    ):
        repository.save(
            nico.id,
            999,
            "bge-m3",
            [0.1, 0.2],
        )


def test_unknown_message_returns_none(
    repository,
    users,
):
    nico, _ = users

    assert repository.get(
        nico.id, 999, "bge-m3"
    ) is None


def test_unknown_user_cannot_access_embedding(
    repository,
    users,
    messages,
):
    nico, _ = users
    message_id, _ = messages

    repository.save(
        nico.id, message_id, "bge-m3", [0.1, 0.2]
    )

    assert repository.get(
        999, message_id, "bge-m3"
    ) is None

    with pytest.raises(
        ValueError,
        match="Message not found for this user",
    ):
        repository.save(
            999, message_id, "bge-m3", [0.9, 0.9]
        )


def test_embedding_can_change_dimensions(
    repository,
    users,
    messages,
):
    nico, _ = users
    message_id, _ = messages

    repository.save(
        nico.id, message_id, "bge-m3", [0.1, 0.2]
    )

    repository.save(
        nico.id, message_id, "bge-m3", [0.3, 0.4, 0.5]
    )

    assert repository.get(
        nico.id, message_id, "bge-m3"
    ) == pytest.approx([0.3, 0.4, 0.5])
