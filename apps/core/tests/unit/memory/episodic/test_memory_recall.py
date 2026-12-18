from unittest.mock import AsyncMock, Mock
from pathlib import Path

from celeste.memory.retrieval.planner import QueryPlan, QueryPlanner
from celeste.memory.episodic.retriever import MemoryRetriever
from celeste.memory.episodic.context_expander import ContextExpander
from celeste.memory.episodic.context_selector import ContextSelector

import pytest

from celeste.memory.episodic.recall import MemoryRecall


USER_ID = "00000000-0000-4000-8000-000000000001"


def make_search():
    return Mock(
        database=Mock(
            user_id=USER_ID,
            path=Path("mock.db"),
        )
    )


@pytest.fixture
def embeddings():
    provider = Mock()
    provider.model = "bge-m3"
    provider.embed = AsyncMock(
        return_value=[[1.0, 0.0]]
    )

    return provider


@pytest.fixture
def search():
    return make_search()


@pytest.mark.asyncio
async def test_recall_generates_query_embedding(embeddings, search):
    search.search.return_value = []

    memory = MemoryRecall(embeddings, search)

    await memory.recall("¿Cómo me llamo?")

    embeddings.embed.assert_awaited_once_with(
        ["¿Cómo me llamo?"]
    )

    search.search.assert_called_once_with(
        [1.0, 0.0],
        model="bge-m3",
        limit=3,
    )


@pytest.mark.asyncio
async def test_recall_orders_memories_chronologically(
    embeddings, search
):
    search.search.return_value = [
        {
            "users_id": USER_ID, "message_id": 8,
            "content": "Recuerdo reciente",
            "score": 0.9,
        },
        {
            "users_id": USER_ID, "message_id": 2,
            "content": "Recuerdo antiguo",
            "score": 0.7,
        },
        {
            "users_id": USER_ID, "message_id": 5,
            "content": "Recuerdo intermedio",
            "score": 0.6,
        },
    ]

    memory = MemoryRecall(embeddings, search)

    results = await memory.recall("Consulta")

    assert [
        result["message_id"]
        for result in results
    ] == [2, 5, 8]


@pytest.mark.asyncio
async def test_recall_accepts_custom_limit(embeddings, search):
    search.search.return_value = []

    memory = MemoryRecall(embeddings, search)

    await memory.recall("Consulta", limit=10)

    search.search.assert_called_once_with(
        [1.0, 0.0],
        model="bge-m3",
        limit=10,
    )


@pytest.mark.asyncio
async def test_recall_handles_empty_query(embeddings, search):
    memory = MemoryRecall(embeddings, search)

    results = await memory.recall("   ")

    assert results == []

    embeddings.embed.assert_not_called()
    search.search.assert_not_called()


@pytest.mark.asyncio
async def test_recall_handles_no_results(embeddings, search):
    search.search.return_value = []

    memory = MemoryRecall(embeddings, search)

    results = await memory.recall("Consulta desconocida")

    assert results == []


@pytest.mark.asyncio
async def test_recall_uses_hybrid_search(embeddings, search):
    hybrid_search = make_search()
    hybrid_search.search.return_value = []

    memory = MemoryRecall(
        embeddings,
        search,
        hybrid_search=hybrid_search,
    )

    await memory.recall("¿Cuánto pesa Kenya?")

    embeddings.embed.assert_awaited_once_with(
        ["¿Cuánto pesa Kenya?"]
    )

    hybrid_search.search.assert_called_once_with(
        "¿Cuánto pesa Kenya?",
        [1.0, 0.0],
        model="bge-m3",
        limit=3,
    )

    search.search.assert_not_called()


@pytest.mark.asyncio
async def test_hybrid_recall_orders_memories(
    embeddings, search
):
    hybrid_search = make_search()

    hybrid_search.search.return_value = [
        {
            "users_id": USER_ID, "message_id": 10,
            "content": "Recuerdo reciente",
            "score": 0.03,
        },
        {
            "users_id": USER_ID, "message_id": 2,
            "content": "Recuerdo antiguo",
            "score": 0.02,
        },
    ]

    memory = MemoryRecall(
        embeddings,
        search,
        hybrid_search=hybrid_search,
    )

    results = await memory.recall("Consulta")

    assert [
        result["message_id"]
        for result in results
    ] == [2, 10]


@pytest.mark.asyncio
async def test_hybrid_recall_accepts_custom_limit(
    embeddings, search
):
    hybrid_search = make_search()
    hybrid_search.search.return_value = []

    memory = MemoryRecall(
        embeddings,
        search,
        hybrid_search=hybrid_search,
    )

    await memory.recall("Consulta", limit=10)

    hybrid_search.search.assert_called_once_with(
        "Consulta",
        [1.0, 0.0],
        model="bge-m3",
        limit=10,
    )


@pytest.mark.asyncio
async def test_hybrid_recall_handles_empty_query(
    embeddings, search
):
    hybrid_search = make_search()

    memory = MemoryRecall(
        embeddings,
        search,
        hybrid_search=hybrid_search,
    )

    results = await memory.recall("   ")

    assert results == []

    embeddings.embed.assert_not_called()
    search.search.assert_not_called()
    hybrid_search.search.assert_not_called()


@pytest.fixture
def planned_memory():

    embeddings = Mock()
    embeddings.model = "test-model"
    embeddings.embed = AsyncMock(
        return_value=[[1.0, 0.0]]
    )

    search = make_search()

    planner = Mock(spec=QueryPlanner)

    planner.plan = AsyncMock(
        return_value=QueryPlan(
            original_query="¿Qué hice ayer?",
            query="actividades realizadas ayer",
            temporal_expression="ayer",
            date_from="2026-12-13",
            date_to="2026-12-14",
        )
    )

    retriever = Mock(spec=MemoryRetriever)
    retriever.search = search
    retriever.retrieve.return_value = []

    memory = MemoryRecall(
        embeddings,
        search,
        planner=planner,
        retriever=retriever,
    )

    return memory, embeddings, search, planner, retriever


@pytest.mark.asyncio
async def test_recall_uses_query_planner(planned_memory):

    memory, _, _, planner, _ = planned_memory

    await memory.recall("¿Qué hice ayer?")

    planner.plan.assert_awaited_once_with(
        "¿Qué hice ayer?"
    )


@pytest.mark.asyncio
async def test_recall_passes_temporal_range(planned_memory):

    memory, _, _, _, retriever = planned_memory

    await memory.recall("¿Qué hice ayer?", limit=5)

    retriever.retrieve.assert_called_once_with(
        [1.0, 0.0],
        model="test-model",
        limit=5,
        date_from="2026-12-13",
        date_to="2026-12-14",
        query="¿Qué hice ayer?",
    )


@pytest.mark.asyncio
async def test_recall_embeds_original_query(planned_memory):

    memory, embeddings, _, _, _ = planned_memory

    await memory.recall("¿Qué hice ayer?")

    embeddings.embed.assert_awaited_once_with(
        ["¿Qué hice ayer?"]
    )


@pytest.mark.asyncio
async def test_recall_without_resolved_dates(planned_memory):

    memory, _, _, planner, retriever = planned_memory

    planner.plan.return_value = QueryPlan(
        original_query="¿Cómo me llamo?",
        query="mi nombre",
    )

    await memory.recall("¿Cómo me llamo?")

    retriever.retrieve.assert_called_once_with(
        [1.0, 0.0],
        model="test-model",
        limit=3,
        date_from=None,
        date_to=None,
        query="¿Cómo me llamo?",
    )


@pytest.mark.asyncio
async def test_planned_recall_orders_memories(planned_memory):

    memory, _, _, _, retriever = planned_memory

    retriever.retrieve.return_value = [
        {"users_id": USER_ID, "message_id": 15, "content": "Recuerdo reciente"},
        {"users_id": USER_ID, "message_id": 3, "content": "Recuerdo antiguo"},
        {"users_id": USER_ID, "message_id": 8, "content": "Recuerdo intermedio"},
    ]

    results = await memory.recall("¿Qué hice ayer?")

    assert [
        result["message_id"]
        for result in results
    ] == [3, 8, 15]


@pytest.mark.asyncio
async def test_empty_recall_skips_planning(planned_memory):

    memory, embeddings, _, planner, retriever = planned_memory

    assert await memory.recall("   ") == []

    planner.plan.assert_not_called()
    embeddings.embed.assert_not_called()
    retriever.retrieve.assert_not_called()


@pytest.fixture
def contextual_memory(planned_memory):

    memory, _, _, _, retriever = planned_memory

    expander = Mock(spec=ContextExpander)
    expander.repository = Mock(database=memory.database)
    selector = Mock(spec=ContextSelector)

    original = [
        {"users_id": USER_ID, "message_id": 10, "content": "Recuerdo principal"},
    ]

    expanded = [
        {
            **original[0],
            "context": [{"id": 11}],
        },
    ]

    selected = [
        {
            "users_id": USER_ID, "message_id": 10,
            "content": "Recuerdo principal",
            "is_primary": True,
        },
        {
            "users_id": USER_ID, "message_id": 11,
            "content": "Contexto asociado",
            "is_primary": False,
        },
    ]

    retriever.retrieve.return_value = original
    expander.expand.return_value = expanded
    selector.select.return_value = selected

    memory.context_expander = expander
    memory.context_selector = selector

    return memory, retriever, expander, selector


@pytest.mark.asyncio
async def test_recall_expands_retrieved_memories(contextual_memory):

    memory, retriever, expander, _ = contextual_memory

    await memory.recall("Consulta")

    expander.expand.assert_called_once_with(
        retriever.retrieve.return_value
    )


@pytest.mark.asyncio
async def test_recall_selects_expanded_context(contextual_memory):

    memory, _, expander, selector = contextual_memory

    await memory.recall("Consulta")

    selector.select.assert_called_once_with(
        expander.expand.return_value
    )


@pytest.mark.asyncio
async def test_recall_returns_selected_context(contextual_memory):

    memory, _, _, selector = contextual_memory

    results = await memory.recall("Consulta")

    assert results == selector.select.return_value
    assert len(results) == 2


@pytest.mark.asyncio
async def test_recall_preserves_rank_before_expansion(contextual_memory):

    memory, retriever, expander, _ = contextual_memory

    retriever.retrieve.return_value = [
        {"users_id": USER_ID, "message_id": 30},
        {"users_id": USER_ID, "message_id": 10},
        {"users_id": USER_ID, "message_id": 20},
    ]

    await memory.recall("Consulta")

    expander.expand.assert_called_once_with([
        {"users_id": USER_ID, "message_id": 30},
        {"users_id": USER_ID, "message_id": 10},
        {"users_id": USER_ID, "message_id": 20},
    ])


@pytest.mark.asyncio
async def test_recall_orders_selected_context(contextual_memory):

    memory, _, _, selector = contextual_memory

    selector.select.return_value = [
        {"users_id": USER_ID, "message_id": 30},
        {"users_id": USER_ID, "message_id": 10},
        {"users_id": USER_ID, "message_id": 20},
    ]

    results = await memory.recall("Consulta")

    assert [
        result["message_id"]
        for result in results
    ] == [10, 20, 30]


@pytest.mark.asyncio
async def test_expansion_failure_preserves_memories(contextual_memory):

    memory, retriever, expander, selector = contextual_memory

    expander.expand.side_effect = RuntimeError(
        "Expansion failed"
    )

    results = await memory.recall("Consulta")

    assert results == retriever.retrieve.return_value

    selector.select.assert_not_called()


@pytest.mark.asyncio
async def test_selection_failure_preserves_memories(contextual_memory):

    memory, retriever, _, selector = contextual_memory

    selector.select.side_effect = RuntimeError(
        "Selection failed"
    )

    results = await memory.recall("Consulta")

    assert results == retriever.retrieve.return_value


@pytest.mark.asyncio
async def test_empty_results_skip_expansion(contextual_memory):

    memory, retriever, expander, selector = contextual_memory

    retriever.retrieve.return_value = []

    results = await memory.recall("Consulta")

    assert results == []

    expander.expand.assert_not_called()
    selector.select.assert_not_called()


@pytest.mark.asyncio
async def test_recall_without_context_selector(contextual_memory):

    memory, retriever, expander, selector = contextual_memory

    memory.context_selector = None

    results = await memory.recall("Consulta")

    assert results == retriever.retrieve.return_value

    expander.expand.assert_not_called()
    selector.select.assert_not_called()


@pytest.mark.asyncio
async def test_recall_without_context_expander(contextual_memory):

    memory, retriever, expander, selector = contextual_memory

    memory.context_expander = None

    results = await memory.recall("Consulta")

    assert results == retriever.retrieve.return_value

    expander.expand.assert_not_called()
    selector.select.assert_not_called()

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    ["vector", "hybrid", "retriever"],
)
async def test_recall_rejects_foreign_results(
    embeddings,
    search,
    source,
):

    memory = MemoryRecall(embeddings, search)

    foreign = {
        "message_id": 1,
        "users_id": (
            "00000000-0000-4000-8000-000000000002"
        ),
        "content": "Recuerdo de Pablo",
    }

    if source == "vector":

        search.search.return_value = [foreign]

    elif source == "hybrid":

        hybrid = make_search()
        hybrid.search.return_value = [foreign]

        memory.hybrid_search = hybrid

    else:

        retriever = Mock(spec=MemoryRetriever)
        retriever.search = search
        retriever.retrieve.return_value = [foreign]

        memory.retriever = retriever

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):
        await memory.recall("Consulta")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "component",
    ["hybrid", "retriever", "expander"],
)
async def test_recall_rejects_foreign_components(
    contextual_memory,
    component,
):

    memory, retriever, expander, _ = contextual_memory

    foreign_database = Mock(
        user_id="00000000-0000-4000-8000-000000000002",
        path=Path("pablo.db"),
    )

    if component == "hybrid":

        memory.hybrid_search = Mock(
            database=foreign_database
        )

    elif component == "retriever":

        retriever.search = Mock(
            database=foreign_database
        )

    else:

        expander.repository.database = foreign_database

    with pytest.raises(
        ValueError,
        match="same memory database",
    ):
        await memory.recall("Consulta")

    memory.embeddings.embed.assert_not_called()


@pytest.mark.asyncio
async def test_recall_rejects_different_database_path(
    embeddings,
    search,
):

    hybrid = make_search()
    hybrid.database.path = Path("different.db")

    memory = MemoryRecall(
        embeddings,
        search,
        hybrid_search=hybrid,
    )

    with pytest.raises(
        ValueError,
        match="same memory database",
    ):
        await memory.recall("Consulta")

    embeddings.embed.assert_not_called()


@pytest.mark.asyncio
async def test_recall_rejects_foreign_selected_context(
    contextual_memory,
):

    memory, _, _, selector = contextual_memory

    selector.select.return_value = [
        {
            "message_id": 1,
            "users_id": (
                "00000000-0000-4000-8000-000000000002"
            ),
            "content": "Contexto de otro usuario",
        },
    ]

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):
        await memory.recall("Consulta")


@pytest.mark.asyncio
async def test_recall_does_not_hide_expansion_validation_error(
    contextual_memory,
):

    memory, _, expander, selector = contextual_memory

    expander.expand.side_effect = ValueError(
        "Memory does not belong to this user"
    )

    with pytest.raises(
        ValueError,
        match="Memory does not belong to this user",
    ):
        await memory.recall("Consulta")

    selector.select.assert_not_called()