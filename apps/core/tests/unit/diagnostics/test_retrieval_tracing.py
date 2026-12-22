import json

from uuid import uuid4
from unittest.mock import AsyncMock, Mock

import pytest

from celeste.diagnostics.context import (
    trace_scope,
    get_user_trace,
)

from celeste.diagnostics.tracing import TraceRecorder

from celeste.memory.database import MemoryDatabase

from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository
from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.text_search import TextSearch
from celeste.memory.episodic.hybrid_search import HybridSearch

from celeste.memory.retrieval.planner import QueryPlanner

from celeste.embeddings.query import QueryEmbedding
from celeste.providers.fake import FakeLLMProvider

from datetime import datetime

from celeste.core.assistant import Celeste

from celeste.memory.episodic.diversity import diversify_results
from celeste.memory.episodic.retriever import MemoryRetriever
from celeste.memory.episodic.context_expander import ContextExpander
from celeste.memory.episodic.context_selector import ContextSelector
from celeste.memory.episodic.recall import MemoryRecall

from celeste.memory.retrieval.temporal import TemporalResolver

from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.embedding_repository import SemanticEmbeddingRepository
from celeste.memory.semantic.evidence_repository import EvidenceRepository
from celeste.memory.semantic.vector_search import SemanticVectorSearch
from celeste.memory.semantic.text_search import SemanticTextSearch
from celeste.memory.semantic.hybrid_search import SemanticHybridSearch
from celeste.memory.semantic.recall import SemanticRecall


@pytest.fixture
def database(tmp_path):

    database = MemoryDatabase(
        tmp_path / "memory.db",
        str(uuid4()),
    )

    database.create()

    repository = EpisodicRepository(database)
    embeddings = EmbeddingRepository(database)

    messages = [
        ("Mi perra se llama Kenya", [1.0, 0.0]),
        ("Trabajo como programador", [0.0, 1.0]),
        ("Me gusta la literatura", [-1.0, 0.0]),
    ]

    for content, vector in messages:

        message_id = repository.add_message(
            "user",
            content,
        )

        embeddings.save(
            message_id,
            "test-model",
            vector,
        )

    return database


@pytest.fixture
def trace(tmp_path, database):

    recorder = TraceRecorder(
        tmp_path / "traces"
    )

    return recorder.start_turn(database.user_id)


def read_events(trace):

    path = (
        trace.recorder.directory
        / trace.user_id
        / "cognitive.jsonl"
    )

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]


def find_event(trace, name):

    return next(
        event["payload"]
        for event in read_events(trace)
        if event["event"] == name
    )


def test_vector_traces_all_scored_candidates(
    database,
    trace,
):

    search = VectorSearch(database)

    expected = search.search(
        [1.0, 0.0],
        model="test-model",
        limit=1,
    )

    with trace_scope(trace):

        results = search.search(
            [1.0, 0.0],
            model="test-model",
            limit=1,
        )

    assert results == expected

    batch = find_event(
        trace,
        "retrieval.vector.batch",
    )

    assert {
        candidate["id"]
        for candidate in batch["candidates"]
    } == {1, 2, 3}

    assert len(results) == 1

    completed = find_event(
        trace,
        "retrieval.vector.completed",
    )

    assert completed["results"] == results


def test_text_traces_effective_fts_query(
    database,
    trace,
):

    search = TextSearch(database)

    with trace_scope(trace):

        results = search.search(
            "KENYA Kenya",
            limit=5,
        )

    started = find_event(
        trace,
        "retrieval.text.started",
    )

    assert started["terms"] == ["kenya"]
    assert started["fts_query"] == '"kenya"'

    completed = find_event(
        trace,
        "retrieval.text.completed",
    )

    assert completed["results"] == results

    assert len(results) == 1
    assert results[0]["message_id"] == 1


def test_hybrid_traces_rankings_and_discards(
    database,
    trace,
):

    search = HybridSearch(
        VectorSearch(database),
        TextSearch(database),
    )

    expected = search.search(
        "Kenya",
        [0.0, 1.0],
        model="test-model",
        limit=1,
    )

    with trace_scope(trace):

        results = search.search(
            "Kenya",
            [0.0, 1.0],
            model="test-model",
            limit=1,
        )

    assert results == expected

    completed = find_event(
        trace,
        "retrieval.hybrid.completed",
    )

    assert len(completed["vector_ranking"]) == 3
    assert len(completed["text_ranking"]) == 1
    assert len(completed["rrf_ranking"]) == 3

    assert completed["selected_ids"] == [
        results[0]["message_id"]
    ]

    assert len(completed["discarded_ids"]) == 2

    assert not (
        set(completed["selected_ids"])
        & set(completed["discarded_ids"])
    )


@pytest.mark.asyncio
async def test_planner_traces_rewritten_query(trace):

    provider = FakeLLMProvider(
        response=(
            '{"query": "lugar de trabajo", '
            '"temporal_expression": null}'
        )
    )

    planner = QueryPlanner(provider)

    with trace_scope(trace):

        plan = await planner.plan(
            "¿Dónde trabajo?"
        )

    completed = find_event(
        trace,
        "retrieval.plan.completed",
    )

    assert plan.query == "lugar de trabajo"

    assert completed["plan"]["original_query"] == (
        "¿Dónde trabajo?"
    )

    assert completed["plan"]["query"] == plan.query


@pytest.mark.asyncio
async def test_planner_traces_fallback(trace):

    planner = QueryPlanner(
        FakeLLMProvider("Invalid JSON")
    )

    with trace_scope(trace):

        plan = await planner.plan("Hola")

    fallback = find_event(
        trace,
        "retrieval.plan.fallback",
    )

    assert plan.query == "Hola"

    assert fallback["reason"] == "planning_failed"

    assert fallback["error_type"] == (
        "JSONDecodeError"
    )


@pytest.mark.asyncio
async def test_query_embedding_traces_reuse(trace):

    provider = Mock()

    provider.model = "test-model"

    provider.embed = AsyncMock(
        return_value=[[1.0, 0.0]]
    )

    embedding = QueryEmbedding(
        provider,
        "Hola",
    )

    with trace_scope(trace):

        first = await embedding.resolve(
            provider,
            "Hola",
        )

        second = await embedding.resolve(
            provider,
            "Hola",
        )

    assert first == second

    provider.embed.assert_awaited_once()

    assert find_event(
        trace,
        "embeddings.query.created",
    )["vector"] == first

    assert find_event(
        trace,
        "embeddings.query.reused",
    )["dimensions"] == 2


def test_foreign_trace_cannot_receive_memory(
    database,
    trace,
):

    foreign_trace = trace.recorder.start_turn(
        str(uuid4())
    )

    search = VectorSearch(database)

    with trace_scope(foreign_trace):

        assert get_user_trace(
            database.user_id
        ) is None

        results = search.search(
            [1.0, 0.0],
            model="test-model",
            limit=1,
        )

    assert results

    assert not (
        trace.recorder.directory
        / foreign_trace.user_id
    ).exists()

def test_diversity_records_duplicate_content(
    database,
    trace,
):

    results = [
        {
            "message_id": 1,
            "users_id": database.user_id,
            "role": "user",
            "content": "Kenya",
        },
        {
            "message_id": 2,
            "users_id": database.user_id,
            "role": "user",
            "content": " kenya ",
        },
        {
            "message_id": 3,
            "users_id": database.user_id,
            "role": "user",
            "content": "NTT DATA",
        },
    ]

    with trace_scope(trace):

        selected = diversify_results(
            results,
            limit=3,
        )

    event = find_event(
        trace,
        "retrieval.diversity.completed",
    )

    assert event["selected_ids"] == [1, 3]
    assert event["duplicate_ids"] == [2]
    assert event["unexamined_ids"] == []

    assert selected == [
        results[0],
        results[2],
    ]


def test_retriever_records_question_penalty(
    database,
    trace,
):

    repository = EpisodicRepository(database)

    message_id = repository.add_message(
        "user",
        "¿Cómo se llama mi perra?",
    )

    EmbeddingRepository(database).save(
        message_id,
        "test-model",
        [1.0, 0.0],
    )

    retriever = MemoryRetriever(
        VectorSearch(database),
        question_factor=0.7,
    )

    with trace_scope(trace):

        retriever.retrieve(
            [1.0, 0.0],
            model="test-model",
            limit=2,
        )

    event = find_event(
        trace,
        "retrieval.episodic.ranked",
    )

    question = next(
        item
        for item in event["adjustments"]
        if item["message_id"] == message_id
    )

    assert question["is_question"] is True

    assert question["adjusted_score"] == (
        pytest.approx(
            question["original_score"] * 0.7
        )
    )


def test_retriever_records_temporal_selection(
    database,
    trace,
):

    retriever = MemoryRetriever(
        VectorSearch(database)
    )

    with trace_scope(trace):

        results = retriever.retrieve(
            [1.0, 0.0],
            model="test-model",
            limit=2,
            date_from="1900-01-01",
            date_to="2100-01-01",
        )

    event = find_event(
        trace,
        "retrieval.episodic.selected",
    )

    assert event["strategy"] == (
        "temporal_and_global"
    )

    assert event["selected_ids"] == [
        result["message_id"]
        for result in results
    ]

    assert any(
        decision["reason"] == "duplicate_id"
        for decision in event["decisions"]
    )

    assert event["temporal_limit"] == 1


def test_context_expansion_and_selection_are_traced(
    database,
    trace,
):

    repository = EpisodicRepository(database)

    search = VectorSearch(database)

    memories = search.search(
        [1.0, 0.0],
        model="test-model",
        limit=1,
    )

    expander = ContextExpander(
        repository,
        before=2,
        after=2,
    )

    selector = ContextSelector(
        context_limit=1,
    )

    with trace_scope(trace):

        expanded = expander.expand(memories)

        selected = selector.select(expanded)

    expansion = find_event(
        trace,
        "retrieval.context.expanded",
    )

    selection = find_event(
        trace,
        "retrieval.context.selected",
    )

    assert expansion["anchors"] == expanded

    assert len(selected) == 2

    assert selection["results"] == selected

    assert selection["discarded_ids"] == [3]


def test_temporal_resolution_is_traced(trace):

    resolver = TemporalResolver()

    with trace_scope(trace):

        result = resolver.resolve(
            "ayer",
            reference=datetime(2026, 12, 20, 12, 0),
        )

    assert result == (
        "2026-12-19",
        "2026-12-20",
    )

    event = find_event(
        trace,
        "retrieval.temporal.resolved",
    )

    assert event["expression"] == "ayer"
    assert event["date_from"] == result[0]
    assert event["date_to"] == result[1]


@pytest.mark.asyncio
async def test_recall_records_effective_query(
    database,
    trace,
):

    embeddings = Mock()

    embeddings.model = "test-model"

    embeddings.embed = AsyncMock(
        return_value=[[1.0, 0.0]]
    )

    planner = QueryPlanner(
        FakeLLMProvider(
            response=(
                '{"query": "nombre de la mascota", '
                '"temporal_expression": null}'
            )
        )
    )

    recall = MemoryRecall(
        embeddings,
        VectorSearch(database),
        planner=planner,
    )

    with trace_scope(trace):

        results = await recall.recall(
            "¿Cómo se llama mi perra?",
            limit=1,
        )

    started = find_event(
        trace,
        "retrieval.episodic.started",
    )

    assert started["planned_query"] == (
        "nombre de la mascota"
    )

    assert started["effective_query"] == (
        "¿Cómo se llama mi perra?"
    )

    completed = find_event(
        trace,
        "retrieval.episodic.completed",
    )

    assert completed["results"] == results


@pytest.mark.asyncio
async def test_semantic_recall_traces_evidence(
    database,
    trace,
):

    repository = SemanticRepository(database)

    observation_id = repository.add_observation(
        "La perra del usuario se llama Kenya.",
        evidence_message_ids=[1],
    )

    SemanticEmbeddingRepository(database).save(
        observation_id,
        "test-model",
        [1.0, 0.0],
    )

    embeddings = Mock()

    embeddings.model = "test-model"

    embeddings.embed = AsyncMock(
        return_value=[[1.0, 0.0]]
    )

    recall = SemanticRecall(
        embeddings,
        SemanticHybridSearch(
            SemanticVectorSearch(database),
            SemanticTextSearch(database),
        ),
        EvidenceRepository(database),
    )

    with trace_scope(trace):

        observations = await recall.recall("Kenya")

    event = find_event(
        trace,
        "retrieval.semantic.completed",
    )

    assert event["observations"] == observations

    assert observations[0]["observation_id"] == (
        observation_id
    )

    assert observations[0]["evidence"][0]["id"] == 1

    vector = find_event(
        trace,
        "retrieval.vector.completed",
    )

    assert vector["source"] == "SEMANTIC"

    text = find_event(
        trace,
        "retrieval.text.completed",
    )

    assert text["source"] == "SEMANTIC"


@pytest.mark.asyncio
async def test_assistant_traces_recent_memory_exclusion(
    database,
    trace,
):

    repository = EpisodicRepository(database)

    memory = Mock(database=database)

    memory.recall = AsyncMock(
        return_value=[
            {
                "message_id": 1,
                "users_id": database.user_id,
                "role": "user",
                "content": "Mi perra se llama Kenya",
                "created_at": "2026-12-20T12:00:00+00:00",
                "score": 1.0,
            }
        ]
    )

    assistant = Celeste(
        FakeLLMProvider(),
        repository,
        memory=memory,
        trace_recorder=trace.recorder,
    )

    await assistant.respond("Hola")

    event = find_event(
        trace,
        "retrieval.context.final",
    )

    assert event["discarded_recent_ids"] == [1]
    assert event["results"] == []

    assert trace.recorder.failed_events == 0


@pytest.mark.asyncio
async def test_assistant_traces_old_role_filter(database, trace):
    repository = EpisodicRepository(database)
    old_assistant_id = repository.add_message("assistant", "Una suposición")
    recent_assistant_id = repository.add_message("assistant", "Respuesta reciente")
    memory = Mock(database=database)
    memory.recall = AsyncMock(return_value=[
        {
            "message_id": message_id,
            "users_id": database.user_id,
            **{
                key: value
                for key, value in repository.get_message(message_id).items()
                if key != "id"
            },
        }
        for message_id in (1, old_assistant_id, recent_assistant_id)
    ])
    assistant = Celeste(
        FakeLLMProvider(),
        repository,
        memory=memory,
        context_limit=1,
        trace_recorder=trace.recorder,
    )

    await assistant.respond("Hola")

    event = find_event(trace, "retrieval.context.final")
    assert event["discarded_recent_ids"] == [recent_assistant_id]
    assert event["discarded_non_user_ids"] == [old_assistant_id]
    assert event["deduplicated_evidence_ids"] == []
    assert [m["message_id"] for m in event["results"]] == [1]
    assert trace.recorder.failed_events == 0


def test_clean_weighted_retrieval_traces_effective_configuration(database, trace):

    search = HybridSearch(
        VectorSearch(database),
        TextSearch(database, filter_stopwords=True),
        vector_weight=2.0,
    )

    with trace_scope(trace):
        search.search("¿Qué está en mi Kenya?", [0.0, 1.0], model="test-model", limit=1)

    hybrid = find_event(trace, "retrieval.hybrid.started")
    lexical = find_event(trace, "retrieval.text.started")

    assert hybrid["vector_weight"] == 2.0
    assert hybrid["text_weight"] == 1.0
    assert lexical["original_terms"] == ["qué", "está", "en", "mi", "kenya"]
    assert lexical["terms"] == ["kenya"]
    assert lexical["filter_stopwords"] is True


def test_clean_stopword_only_query_traced_as_skipped(database, trace):

    search = TextSearch(database, filter_stopwords=True)

    with trace_scope(trace):
        results = search.search("¿Qué está en mi?")

    assert not results
    skipped = find_event(trace, "retrieval.text.skipped")
    assert skipped["reason"] == "only_stopwords"
