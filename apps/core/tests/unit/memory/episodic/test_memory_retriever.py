
import pytest

from unittest.mock import Mock

from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.retriever import MemoryRetriever


USER_ID = "00000000-0000-4000-8000-000000000001"


def make_search():

    search = Mock(spec=VectorSearch)
    search.database = Mock(user_id=USER_ID)
    return search


def make_result(message_id, content):

    return {
        "message_id": message_id,
        "users_id": USER_ID,
        "role": "user",
        "content": content,
        "score": 0.8,
    }


@pytest.fixture
def search():
    return make_search()


@pytest.fixture
def retriever(search):
    return MemoryRetriever(search)


def test_global_retrieval(search, retriever):

    search.search.return_value = [
        make_result(1, "Hola"),
        make_result(2, "Hola"),
        make_result(3, "Me llamo Daniel"),
    ]

    results = retriever.retrieve(
        [1.0, 0.0],
        model="test-model",
    )

    assert [
        result["message_id"]
        for result in results
    ] == [1, 3]

    search.search.assert_called_once()


def test_combines_global_and_temporal(search, retriever):

    search.search.side_effect = [
        [
            make_result(1, "Global 1"),
            make_result(2, "Global 2"),
            make_result(3, "Global 3"),
        ],
        [
            make_result(4, "Temporal 1"),
            make_result(5, "Temporal 2"),
        ],
    ]

    results = retriever.retrieve(
        [1.0, 0.0],
        model="test-model",
        date_from="2026-06-01",
        date_to="2026-07-01",
    )

    assert [
        result["message_id"]
        for result in results
    ] == [4, 5, 1, 2, 3]


def test_passes_temporal_filters(search, retriever):

    search.search.return_value = []

    retriever.retrieve(
        [1.0, 0.0],
        model="test-model",
        date_from="2026-06-01",
        date_to="2026-07-01",
    )

    assert search.search.call_count == 2

    temporal_call = search.search.call_args_list[1]

    assert temporal_call.kwargs["date_from"] == "2026-06-01"
    assert temporal_call.kwargs["date_to"] == "2026-07-01"


def test_removes_duplicate_ids(search, retriever):

    shared = make_result(1, "Recuerdo compartido")

    search.search.side_effect = [
        [
            shared,
            make_result(2, "Global"),
        ],
        [
            shared,
            make_result(3, "Temporal"),
        ],
    ]

    results = retriever.retrieve(
        [1.0, 0.0],
        model="test-model",
        date_from="2026-06-01",
    )

    assert [
        result["message_id"]
        for result in results
    ] == [1, 3, 2]


def test_removes_duplicate_content(search, retriever):

    search.search.side_effect = [
        [
            make_result(1, "Hola"),
            make_result(2, "Global"),
        ],
        [
            make_result(3, "HOLA"),
            make_result(4, "Temporal"),
        ],
    ]

    results = retriever.retrieve(
        [1.0, 0.0],
        model="test-model",
        date_from="2026-06-01",
    )

    assert [
        result["message_id"]
        for result in results
    ] == [3, 4, 2]


def test_fills_missing_temporal_results(search, retriever):

    search.search.side_effect = [
        [
            make_result(1, "Global 1"),
            make_result(2, "Global 2"),
            make_result(3, "Global 3"),
            make_result(4, "Global 4"),
        ],
        [
            make_result(5, "Temporal 1"),
        ],
    ]

    results = retriever.retrieve(
        [1.0, 0.0],
        model="test-model",
        date_from="2026-06-01",
    )

    assert len(results) == 5


def test_fills_missing_global_results(search, retriever):

    search.search.side_effect = [
        [
            make_result(1, "Global 1"),
        ],
        [
            make_result(2, "Temporal 1"),
            make_result(3, "Temporal 2"),
            make_result(4, "Temporal 3"),
            make_result(5, "Temporal 4"),
        ],
    ]

    results = retriever.retrieve(
        [1.0, 0.0],
        model="test-model",
        date_from="2026-06-01",
    )

    assert len(results) == 5


def test_respects_limit(search, retriever):

    search.search.return_value = [
        make_result(i, f"Recuerdo {i}")
        for i in range(1, 20)
    ]

    results = retriever.retrieve(
        [1.0, 0.0],
        model="test-model",
        limit=3,
        date_from="2026-06-01",
    )

    assert len(results) == 3


def test_empty_results(search, retriever):

    search.search.return_value = []

    assert retriever.retrieve(
        [1.0, 0.0],
        model="test-model",
        date_from="2026-06-01",
    ) == []


def test_invalid_limit(retriever):

    with pytest.raises(ValueError):

        retriever.retrieve(
            [1.0, 0.0],
            model="test-model",
            limit=0,
        )


def test_invalid_candidate_limit(search):

    with pytest.raises(ValueError):

        MemoryRetriever(
            search,
            candidate_limit=0,
        )


def test_candidate_limit_respects_requested_limit(search):

    search.search.return_value = []

    retriever = MemoryRetriever(
        search,
        candidate_limit=2,
    )

    retriever.retrieve(
        [1.0, 0.0],
        model="test-model",
        limit=5,
    )

    assert search.search.call_args.kwargs["limit"] == 5

def test_rejects_foreign_global_result(
    search,
    retriever,
):

    result = make_result(
        1,
        "Recuerdo de Pablo",
    )

    result["users_id"] = (
        "00000000-0000-4000-8000-000000000002"
    )

    search.search.return_value = [result]

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):
        retriever.retrieve(
            [1.0, 0.0],
            model="test-model",
        )


def test_rejects_foreign_temporal_result(
    search,
    retriever,
):

    valid = make_result(
        1,
        "Recuerdo de Nico",
    )

    foreign = make_result(
        2,
        "Recuerdo de Pablo",
    )

    foreign["users_id"] = (
        "00000000-0000-4000-8000-000000000002"
    )

    search.search.side_effect = [
        [valid],
        [foreign],
    ]

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):
        retriever.retrieve(
            [1.0, 0.0],
            model="test-model",
            date_from="2026-06-01",
            date_to="2026-07-01",
        )


def test_rejects_results_without_owner(
    search,
    retriever,
):

    result = make_result(
        1,
        "Recuerdo sin propietario",
    )

    del result["users_id"]

    search.search.return_value = [result]

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):
        retriever.retrieve(
            [1.0, 0.0],
            model="test-model",
        )