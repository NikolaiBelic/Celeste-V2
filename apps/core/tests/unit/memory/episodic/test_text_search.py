
import pytest

from celeste.storage.database import Database
from celeste.memory.episodic.repository import ConversationRepository
from celeste.memory.episodic.text_search import TextSearch


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()

    return db


def test_search_finds_matching_messages(database):
    repository = ConversationRepository(database)
    search = TextSearch(database)

    conversation_id = repository.create()

    message_id = repository.add_message(
        conversation_id,
        "user",
        "Mi perro se llama Kenya.",
    )

    repository.add_message(
        conversation_id,
        "user",
        "Trabajo como desarrollador.",
    )

    results = search.search("Kenya")

    assert len(results) == 1
    assert results[0]["message_id"] == message_id


def test_search_orders_results_by_relevance(database):
    repository = ConversationRepository(database)
    search = TextSearch(database)

    conversation_id = repository.create()

    best_match = repository.add_message(
        conversation_id,
        "user",
        "Viaje Asturias",
    )

    repository.add_message(
        conversation_id,
        "user",
        "Viaje Madrid",
    )

    results = search.search("Viaje Asturias")

    assert len(results) == 2
    assert results[0]["message_id"] == best_match


def test_search_respects_limit(database):
    repository = ConversationRepository(database)
    search = TextSearch(database)

    conversation_id = repository.create()

    for i in range(10):
        repository.add_message(
            conversation_id,
            "user",
            f"Mensaje sobre Kenya número {i}",
        )

    results = search.search("Kenya", limit=3)

    assert len(results) == 3


def test_search_handles_natural_language_query(database):
    repository = ConversationRepository(database)
    search = TextSearch(database)

    conversation_id = repository.create()

    repository.add_message(
        conversation_id,
        "user",
        "Kenya pesa 16 kilos.",
    )

    results = search.search("¿Cuánto pesa Kenya?")

    assert len(results) == 1
    assert results[0]["content"] == "Kenya pesa 16 kilos."


def test_search_preserves_metadata(database):
    repository = ConversationRepository(database)
    search = TextSearch(database)

    conversation_id = repository.create()

    message_id = repository.add_message(
        conversation_id,
        "user",
        "Me gusta Asturias.",
    )

    result = search.search("Asturias")[0]

    assert result["message_id"] == message_id
    assert result["conversation_id"] == conversation_id
    assert result["role"] == "user"
    assert result["content"] == "Me gusta Asturias."
    assert result["created_at"]
    assert isinstance(result["score"], float)


def test_search_across_conversations(database):
    repository = ConversationRepository(database)
    search = TextSearch(database)

    first = repository.create()
    second = repository.create()

    repository.add_message(
        first, "user", "Kenya pesa 16 kilos."
    )

    repository.add_message(
        second, "user", "Kenya ha comido."
    )

    results = search.search("Kenya")

    assert len(results) == 2

    assert {
        result["conversation_id"]
        for result in results
    } == {first, second}


def test_search_handles_empty_query(database):
    search = TextSearch(database)

    assert search.search("") == []
    assert search.search("   ") == []
    assert search.search("¿?!") == []


def test_search_handles_no_matches(database):
    repository = ConversationRepository(database)
    search = TextSearch(database)

    conversation_id = repository.create()

    repository.add_message(
        conversation_id,
        "user",
        "Me gusta programar.",
    )

    assert search.search("Asturias") == []


def test_search_handles_special_characters(database):
    repository = ConversationRepository(database)
    search = TextSearch(database)

    conversation_id = repository.create()

    repository.add_message(
        conversation_id,
        "user",
        "Mi perro se llama Kenya.",
    )

    results = search.search('"Kenya" (OR) * ?')

    assert len(results) == 1


def test_search_rejects_invalid_limit(database):
    search = TextSearch(database)

    with pytest.raises(ValueError):
        search.search("Kenya", limit=0)

    with pytest.raises(ValueError):
        search.search("Kenya", limit=-1)
