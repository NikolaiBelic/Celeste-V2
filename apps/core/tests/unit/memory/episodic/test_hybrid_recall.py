from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository
from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.text_search import TextSearch
from celeste.memory.episodic.hybrid_search import HybridSearch
from celeste.memory.episodic.retriever import MemoryRetriever
from celeste.memory.episodic.recall import MemoryRecall


DATE_FROM = "2026-06-01T00:00:00+00:00"
DATE_TO = "2026-07-01T00:00:00+00:00"

QUERY = "Kenya"
VECTOR = [1.0, 0.0]
MODEL = "bge-m3"


@pytest.fixture
def database(tmp_path):

    database = MemoryDatabase(
        tmp_path / "memory.db",
        str(uuid4()),
    )

    database.create()

    return database


@pytest.fixture
def components(database):

    vector_search = VectorSearch(database)
    text_search = TextSearch(database)

    hybrid = HybridSearch(
        vector_search,
        text_search,
    )

    retriever = MemoryRetriever(
        vector_search,
        hybrid_search=hybrid,
    )

    return vector_search, hybrid, retriever


@pytest.fixture
def records(database):

    messages = EpisodicRepository(database)
    embeddings = EmbeddingRepository(database)

    outside = messages.add_message(
        "user",
        "Kenya fue al veterinario en mayo.",
    )

    inside = messages.add_message(
        "user",
        "Kenya llego a casa en junio.",
    )

    embeddings.save(
        outside,
        MODEL,
        VECTOR,
    )

    # El segundo mensaje no tiene embedding.
    # Solo se puede recuperar mediante FTS5.

    with closing(database.connect()) as connection:

        connection.executemany(
            """
            UPDATE episodic_messages
            SET created_at = ?
            WHERE id = ?
            """,
            [
                (
                    "2026-05-15T00:00:00+00:00",
                    outside,
                ),
                (
                    "2026-06-15T00:00:00+00:00",
                    inside,
                ),
            ],
        )

        connection.commit()

    return outside, inside


def make_embeddings():

    return Mock(
        model=MODEL,
        embed=AsyncMock(
            return_value=[VECTOR],
        ),
    )


def make_planner():

    return Mock(
        plan=AsyncMock(
            return_value=SimpleNamespace(
                date_from=DATE_FROM,
                date_to=DATE_TO,
            )
        )
    )


def test_retriever_recovers_text_only_memory(
    components,
    records,
):

    vector_search, _, retriever = components

    outside, inside = records

    vector_results = vector_search.search(
        VECTOR,
        MODEL,
    )

    assert [
        result["message_id"]
        for result in vector_results
    ] == [outside]

    results = retriever.retrieve(
        VECTOR,
        model=MODEL,
        query=QUERY,
        limit=5,
    )

    assert {
        result["message_id"]
        for result in results
    } == {
        outside,
        inside,
    }


def test_temporal_retrieval_with_single_result(
    components,
    records,
):

    _, _, retriever = components

    outside, inside = records

    global_results = retriever.retrieve(
        VECTOR,
        model=MODEL,
        query=QUERY,
        limit=1,
    )

    assert global_results[0]["message_id"] == outside

    temporal_results = retriever.retrieve(
        VECTOR,
        model=MODEL,
        query=QUERY,
        limit=1,
        date_from=DATE_FROM,
        date_to=DATE_TO,
    )

    assert [
        result["message_id"]
        for result in temporal_results
    ] == [inside]


@pytest.mark.parametrize(
    "query",
    [None, "   "],
)
def test_hybrid_retriever_requires_query(
    components,
    query,
):

    _, _, retriever = components

    with pytest.raises(
        ValueError,
        match="Query is required for hybrid retrieval",
    ):

        retriever.retrieve(
            VECTOR,
            model=MODEL,
            query=query,
        )


@pytest.mark.parametrize(
    "same_owner",
    [True, False],
)
def test_retriever_rejects_different_memory(
    database,
    tmp_path,
    same_owner,
):

    other_database = MemoryDatabase(
        tmp_path / "other.db",
        (
            database.user_id
            if same_owner
            else str(uuid4())
        ),
    )

    other_database.create()

    foreign_hybrid = HybridSearch(
        VectorSearch(other_database),
        TextSearch(other_database),
    )

    with pytest.raises(
        ValueError,
        match="Retrieval components must use",
    ):

        MemoryRetriever(
            VectorSearch(database),
            hybrid_search=foreign_hybrid,
        )


@pytest.mark.asyncio
async def test_complete_hybrid_recall(
    components,
    records,
):

    vector_search, _, retriever = components

    _, inside = records

    embeddings = make_embeddings()
    planner = make_planner()

    memory = MemoryRecall(
        embeddings,
        vector_search,
        planner=planner,
        retriever=retriever,
    )

    results = await memory.recall(
        QUERY,
        limit=1,
    )

    assert len(results) == 1

    assert results[0]["message_id"] == inside

    assert results[0]["users_id"] == (
        vector_search.database.user_id
    )

    embeddings.embed.assert_awaited_once_with(
        [QUERY]
    )

    planner.plan.assert_awaited_once_with(
        QUERY
    )


@pytest.mark.asyncio
async def test_recall_rejects_competing_retrieval_routes(
    components,
):

    vector_search, hybrid, retriever = components

    embeddings = make_embeddings()

    memory = MemoryRecall(
        embeddings,
        vector_search,
        hybrid_search=hybrid,
        retriever=retriever,
    )

    with pytest.raises(
        ValueError,
        match="Hybrid search must be configured",
    ):

        await memory.recall(QUERY)

    embeddings.embed.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "use_hybrid",
    [True, False],
)
async def test_direct_recall_respects_temporal_range(
    components,
    records,
    use_hybrid,
):

    vector_search, hybrid, _ = components

    _, inside = records

    memory = MemoryRecall(
        make_embeddings(),
        vector_search,
        hybrid_search=hybrid if use_hybrid else None,
        planner=make_planner(),
    )

    results = await memory.recall(
        QUERY,
        limit=5,
    )

    expected = [inside] if use_hybrid else []

    assert [
        result["message_id"]
        for result in results
    ] == expected