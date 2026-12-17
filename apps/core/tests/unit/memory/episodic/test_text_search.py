
import pytest

from celeste.storage.database import Database
from celeste.users import UserRepository
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.text_search import TextSearch


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()
    return db


@pytest.fixture
def repository(database):
    return EpisodicRepository(database)


@pytest.fixture
def search(database):
    return TextSearch(database)


@pytest.fixture
def users(database):
    repository = UserRepository(database)

    nico = repository.create("Nico", is_admin=True)
    pablo = repository.create("Pablo")

    return nico, pablo


def test_search_finds_matching_messages(
    repository,
    search,
    users,
):
    nico, _ = users

    message_id = repository.add_message(
        nico.id,
        "user",
        "Mi perra se llama Kenya.",
    )

    repository.add_message(
        nico.id,
        "user",
        "Trabajo como desarrollador.",
    )

    results = search.search(nico.id, "Kenya")

    assert len(results) == 1
    assert results[0]["message_id"] == message_id


def test_search_orders_results_by_relevance(
    repository,
    search,
    users,
):
    nico, _ = users

    best_match = repository.add_message(
        nico.id,
        "user",
        "Viaje Asturias",
    )

    repository.add_message(
        nico.id,
        "user",
        "Viaje Madrid",
    )

    results = search.search(
        nico.id,
        "Viaje Asturias",
    )

    assert len(results) == 2
    assert results[0]["message_id"] == best_match


def test_search_respects_limit(
    repository,
    search,
    users,
):
    nico, _ = users

    for i in range(10):
        repository.add_message(
            nico.id,
            "user",
            f"Mensaje sobre Kenya número {i}",
        )

    results = search.search(
        nico.id,
        "Kenya",
        limit=3,
    )

    assert len(results) == 3


def test_search_handles_natural_language_query(
    repository,
    search,
    users,
):
    nico, _ = users

    repository.add_message(
        nico.id,
        "user",
        "Kenya pesa 16 kilos.",
    )

    results = search.search(
        nico.id,
        "¿Cuánto pesa Kenya?",
    )

    assert len(results) == 1
    assert results[0]["content"] == "Kenya pesa 16 kilos."


def test_search_preserves_metadata(
    repository,
    search,
    users,
):
    nico, _ = users

    message_id = repository.add_message(
        nico.id,
        "user",
        "Me gusta Asturias.",
    )

    result = search.search(
        nico.id,
        "Asturias",
    )[0]

    assert result["message_id"] == message_id
    assert result["users_id"] == nico.id
    assert result["role"] == "user"
    assert result["content"] == "Me gusta Asturias."
    assert result["created_at"]
    assert isinstance(result["score"], float)
    assert "conversation_id" not in result


def test_search_isolates_users(
    repository,
    search,
    users,
):
    nico, pablo = users

    first = repository.add_message(
        nico.id,
        "user",
        "Kenya pesa 16 kilos.",
    )

    second = repository.add_message(
        pablo.id,
        "user",
        "Kenya es una perra.",
    )

    nico_results = search.search(nico.id, "Kenya")
    pablo_results = search.search(pablo.id, "Kenya")

    assert [
        r["message_id"] for r in nico_results
    ] == [first]

    assert [
        r["message_id"] for r in pablo_results
    ] == [second]

    assert all(
        r["users_id"] == nico.id
        for r in nico_results
    )

    assert all(
        r["users_id"] == pablo.id
        for r in pablo_results
    )


@pytest.mark.parametrize(
    "query",
    ["", "   ", "¿?!"],
)
def test_search_handles_empty_query(
    search,
    users,
    query,
):
    nico, _ = users

    assert search.search(nico.id, query) == []


def test_search_handles_no_matches(
    repository,
    search,
    users,
):
    nico, _ = users

    repository.add_message(
        nico.id,
        "user",
        "Me gusta programar.",
    )

    assert search.search(
        nico.id, "Asturias"
    ) == []


def test_search_handles_special_characters(
    repository,
    search,
    users,
):
    nico, _ = users

    repository.add_message(
        nico.id,
        "user",
        "Mi perra se llama Kenya.",
    )

    results = search.search(
        nico.id,
        '"Kenya" (OR) * ?',
    )

    assert len(results) == 1


@pytest.mark.parametrize("limit", [0, -1])
def test_search_rejects_invalid_limit(
    search,
    users,
    limit,
):
    nico, _ = users

    with pytest.raises(
        ValueError,
        match="Search limit must be positive",
    ):
        search.search(
            nico.id,
            "Kenya",
            limit=limit,
        )


def test_user_filter_is_applied_before_limit(
    repository,
    search,
    users,
):
    nico, pablo = users

    own_message = repository.add_message(
        nico.id,
        "user",
        "Mi perra se llama Kenya.",
    )

    for _ in range(20):
        repository.add_message(
            pablo.id,
            "user",
            "Kenya Kenya Kenya Kenya",
        )

    results = search.search(
        nico.id,
        "Kenya",
        limit=1,
    )

    assert len(results) == 1
    assert results[0]["message_id"] == own_message


def test_foreign_only_matches_are_not_returned(
    repository,
    search,
    users,
):
    nico, pablo = users

    repository.add_message(
        pablo.id,
        "user",
        "Estoy estudiando medicina.",
    )

    assert search.search(
        nico.id,
        "medicina",
    ) == []


def test_unknown_user_returns_no_results(
    repository,
    search,
    users,
):
    nico, _ = users

    repository.add_message(
        nico.id,
        "user",
        "Kenya pesa 16 kilos.",
    )

    assert search.search(999, "Kenya") == []


def test_duplicate_terms_do_not_change_results(
    repository,
    search,
    users,
):
    nico, _ = users

    repository.add_message(
        nico.id,
        "user",
        "Kenya pesa 16 kilos.",
    )

    assert search.search(
        nico.id,
        "Kenya Kenya KENYA",
    ) == search.search(
        nico.id,
        "Kenya",
    )


def test_search_ignores_accents(
    repository,
    search,
    users,
):
    nico, _ = users

    repository.add_message(
        nico.id,
        "user",
        "Me gusta la programación.",
    )

    results = search.search(
        nico.id,
        "programacion",
    )

    assert len(results) == 1


def test_search_ignores_case(
    repository,
    search,
    users,
):
    nico, _ = users

    repository.add_message(
        nico.id,
        "user",
        "Mi perra se llama Kenya.",
    )

    assert len(
        search.search(nico.id, "KENYA")
    ) == 1


def test_search_can_find_assistant_messages(
    repository,
    search,
    users,
):
    nico, _ = users

    message_id = repository.add_message(
        nico.id,
        "assistant",
        "Podemos estudiar ciberseguridad.",
    )

    results = search.search(
        nico.id,
        "ciberseguridad",
    )

    assert len(results) == 1
    assert results[0]["message_id"] == message_id
    assert results[0]["role"] == "assistant"
