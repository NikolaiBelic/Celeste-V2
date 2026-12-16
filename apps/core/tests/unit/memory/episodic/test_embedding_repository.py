import pytest

from celeste.storage.database import Database
from celeste.memory.episodic.repository import ConversationRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()

    return db


@pytest.fixture
def message_id(database):
    repository = ConversationRepository(database)

    conversation_id = repository.create()

    return repository.add_message(
        conversation_id,
        "user",
        "Mi perro se llama Kenya.",
    )


def test_save_and_retrieve_embedding(database, message_id):
    repository = EmbeddingRepository(database)

    vector = [0.1, 0.2, 0.3]

    repository.save(message_id, "bge-m3", vector)

    stored = repository.get(message_id, "bge-m3")

    assert stored == pytest.approx(vector)


def test_missing_embedding(database, message_id):
    repository = EmbeddingRepository(database)

    assert repository.get(message_id, "bge-m3") is None


def test_update_existing_embedding(database, message_id):
    repository = EmbeddingRepository(database)

    repository.save(message_id, "bge-m3", [0.1, 0.2])
    repository.save(message_id, "bge-m3", [0.3, 0.4])

    stored = repository.get(message_id, "bge-m3")

    assert stored == pytest.approx([0.3, 0.4])


def test_embeddings_are_isolated_by_model(database, message_id):
    repository = EmbeddingRepository(database)

    repository.save(message_id, "model-a", [0.1, 0.2])
    repository.save(message_id, "model-b", [0.3, 0.4])

    assert repository.get(
        message_id, "model-a"
    ) == pytest.approx([0.1, 0.2])

    assert repository.get(
        message_id, "model-b"
    ) == pytest.approx([0.3, 0.4])


def test_empty_embedding_is_rejected(database, message_id):
    repository = EmbeddingRepository(database)

    with pytest.raises(ValueError):
        repository.save(message_id, "bge-m3", [])


def test_embedding_survives_reopening(database, message_id):
    repository = EmbeddingRepository(database)

    repository.save(message_id, "bge-m3", [0.1, 0.2])

    reopened_database = Database(database.path)
    reopened_repository = EmbeddingRepository(reopened_database)

    stored = reopened_repository.get(message_id, "bge-m3")

    assert stored == pytest.approx([0.1, 0.2])