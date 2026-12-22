import pytest

from uuid import uuid4
from contextlib import closing

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.text_search import TextSearch


@pytest.fixture
def databases(tmp_path):

    nico_id = str(uuid4())
    pablo_id = str(uuid4())

    nico = MemoryDatabase(
        tmp_path / f"{nico_id}.db",
        nico_id,
    )

    pablo = MemoryDatabase(
        tmp_path / f"{pablo_id}.db",
        pablo_id,
    )

    nico.create()
    pablo.create()

    return nico, pablo


@pytest.fixture
def repository(databases):
    return EpisodicRepository(databases[0])


@pytest.fixture
def search(databases):
    return TextSearch(databases[0])


def test_search_finds_matching_messages(
    repository,
    search,
):

    message_id = repository.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    repository.add_message(
        "user",
        "Trabajo como desarrollador.",
    )

    results = search.search("Kenya")

    assert len(results) == 1
    assert results[0]["message_id"] == message_id


def test_search_orders_results_by_relevance(
    repository,
    search,
):

    best_match = repository.add_message(
        "user",
        "Viaje Asturias",
    )

    repository.add_message(
        "user",
        "Viaje Madrid",
    )

    results = search.search("Viaje Asturias")

    assert len(results) == 2
    assert results[0]["message_id"] == best_match


def test_search_respects_limit(repository, search):

    for i in range(10):

        repository.add_message(
            "user",
            f"Mensaje sobre Kenya número {i}",
        )

    results = search.search(
        "Kenya",
        limit=3,
    )

    assert len(results) == 3


def test_search_handles_natural_language_query(
    repository,
    search,
):

    repository.add_message(
        "user",
        "Kenya pesa 16 kilos.",
    )

    results = search.search(
        "¿Cuánto pesa Kenya?"
    )

    assert len(results) == 1

    assert results[0]["content"] == (
        "Kenya pesa 16 kilos."
    )


def test_search_preserves_metadata(
    repository,
    search,
):

    message_id = repository.add_message(
        "user",
        "Me gusta Asturias.",
    )

    result = search.search("Asturias")[0]

    assert result["message_id"] == message_id

    assert result["users_id"] == (
        repository.database.user_id
    )

    assert result["role"] == "user"
    assert result["content"] == "Me gusta Asturias."
    assert result["created_at"]
    assert isinstance(result["score"], float)
    assert "conversation_id" not in result


def test_search_isolates_users(databases):

    nico, pablo = databases

    first = EpisodicRepository(nico).add_message(
        "user",
        "Kenya pesa 16 kilos.",
    )

    second = EpisodicRepository(pablo).add_message(
        "user",
        "Kenya es una perra.",
    )

    assert first == second

    nico_results = TextSearch(nico).search("Kenya")
    pablo_results = TextSearch(pablo).search("Kenya")

    assert len(nico_results) == 1
    assert len(pablo_results) == 1

    assert nico_results[0]["content"] == (
        "Kenya pesa 16 kilos."
    )

    assert pablo_results[0]["content"] == (
        "Kenya es una perra."
    )

    assert nico_results[0]["users_id"] == nico.user_id
    assert pablo_results[0]["users_id"] == pablo.user_id


@pytest.mark.parametrize(
    "query",
    ["", "   ", "¿?!"],
)
def test_search_handles_empty_query(search, query):

    assert search.search(query) == []


def test_search_handles_no_matches(
    repository,
    search,
):

    repository.add_message(
        "user",
        "Me gusta programar.",
    )

    assert search.search("Asturias") == []


def test_search_handles_special_characters(
    repository,
    search,
):

    repository.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    results = search.search(
        '"Kenya" (OR) * ?'
    )

    assert len(results) == 1


@pytest.mark.parametrize("limit", [0, -1])
def test_search_rejects_invalid_limit(
    search,
    limit,
):

    with pytest.raises(
        ValueError,
        match="Search limit must be positive",
    ):

        search.search(
            "Kenya",
            limit=limit,
        )


def test_foreign_messages_do_not_affect_limit(
    databases,
):

    nico, pablo = databases

    own_message = EpisodicRepository(nico).add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    pablo_repository = EpisodicRepository(pablo)

    for _ in range(20):

        pablo_repository.add_message(
            "user",
            "Kenya Kenya Kenya Kenya",
        )

    results = TextSearch(nico).search(
        "Kenya",
        limit=1,
    )

    assert len(results) == 1

    assert results[0]["message_id"] == own_message

    assert results[0]["users_id"] == nico.user_id

    assert results[0]["content"] == (
        "Mi perra se llama Kenya."
    )


def test_foreign_only_matches_are_not_returned(
    databases,
):

    nico, pablo = databases

    EpisodicRepository(pablo).add_message(
        "user",
        "Estoy estudiando medicina.",
    )

    assert TextSearch(nico).search(
        "medicina"
    ) == []


def test_wrong_owner_cannot_search_memory(
    repository,
):

    repository.add_message(
        "user",
        "Kenya pesa 16 kilos.",
    )

    wrong_database = MemoryDatabase(
        repository.database.path,
        str(uuid4()),
    )

    search = TextSearch(wrong_database)

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):

        search.search("Kenya")


def test_duplicate_terms_do_not_change_results(
    repository,
    search,
):

    repository.add_message(
        "user",
        "Kenya pesa 16 kilos.",
    )

    assert search.search(
        "Kenya Kenya KENYA"
    ) == search.search(
        "Kenya"
    )


def test_search_ignores_accents(
    repository,
    search,
):

    repository.add_message(
        "user",
        "Me gusta la programación.",
    )

    results = search.search("programacion")

    assert len(results) == 1


def test_search_ignores_case(
    repository,
    search,
):

    repository.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    assert len(search.search("KENYA")) == 1


def test_search_can_find_assistant_messages(
    repository,
    search,
):

    message_id = repository.add_message(
        "assistant",
        "Podemos estudiar ciberseguridad.",
    )

    results = search.search("ciberseguridad")

    assert len(results) == 1

    assert results[0]["message_id"] == message_id

    assert results[0]["role"] == "assistant"


def test_bm25_statistics_are_isolated_by_memory(
    databases,
):

    nico, pablo = databases

    nico_repository = EpisodicRepository(nico)

    for content in [
        "Kenya",
        "Asturias",
        "Kenya pesa 16 kilos.",
        "Trabajo como desarrollador.",
        "Me gusta la programación.",
        "Estoy aprendiendo ciberseguridad.",
    ]:

        nico_repository.add_message(
            "user",
            content,
        )

    search = TextSearch(nico)

    query = "Kenya Asturias"

    before = search.search(
        query,
        limit=10,
    )

    assert len(before) == 3

    assert len({
        result["score"]
        for result in before
    }) > 1

    with closing(pablo.connect()) as connection:

        connection.executemany("""
            INSERT INTO episodic_messages (
                role,
                content,
                created_at
            )
            VALUES ('user', ?, ?)
        """, [
            (
                f"Kenya Kenya Kenya medicina {i}",
                "2026-12-18T10:00:00+00:00",
            )
            for i in range(10000)
        ])

        connection.commit()

    after = search.search(
        query,
        limit=10,
    )

    assert before == after

    assert all(
        result["users_id"] == nico.user_id
        for result in after
    )


def test_clean_search_ignores_spanish_function_words(repository):

    noise = repository.add_message("user", "Mi madre está en casa.")
    target = repository.add_message("user", "Julia estudia nutrición.")

    search = TextSearch(repository.database, filter_stopwords=True)

    results = search.search("¿Qué está estudiando mi pareja? Nutrición")
    assert [row["message_id"] for row in results] == [target]
    assert noise != target


def test_clean_search_skips_stopword_only_query(repository):

    repository.add_message("user", "Mi perro está aquí.")

    search = TextSearch(repository.database, filter_stopwords=True)

    assert search.search("¿Qué está en mi?") == []


def test_clean_search_preserves_names_numbers_and_no(repository):

    target = repository.add_message("user", "No tengo alergia. Julia cumple 6 años.")

    search = TextSearch(repository.database, filter_stopwords=True)

    for query in ("Julia", "6", "no"):
        assert [row["message_id"] for row in search.search(query)] == [target]
