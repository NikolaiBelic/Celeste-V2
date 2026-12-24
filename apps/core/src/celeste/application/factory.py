from celeste.core.assistant import Celeste
from celeste.diagnostics.tracing import TraceRecorder
from celeste.providers import LLMProvider
from celeste.users.models import User

from celeste.embeddings.ollama import OllamaEmbeddingProvider

from celeste.memory.manager import MemoryManager

from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.episodic.embedding_repository import EmbeddingRepository
from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.text_search import TextSearch
from celeste.memory.episodic.hybrid_search import HybridSearch
from celeste.memory.episodic.recall import MemoryRecall
from celeste.memory.episodic.indexer import MemoryIndexer
from celeste.memory.episodic.retriever import MemoryRetriever
from celeste.memory.episodic.context_expander import ContextExpander
from celeste.memory.episodic.context_selector import ContextSelector

from celeste.memory.retrieval.planner import QueryPlanner

from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.evidence_repository import EvidenceRepository
from celeste.memory.semantic.embedding_repository import (
    SemanticEmbeddingRepository,
)
from celeste.memory.semantic.vector_search import SemanticVectorSearch
from celeste.memory.semantic.text_search import SemanticTextSearch
from celeste.memory.semantic.hybrid_search import SemanticHybridSearch
from celeste.memory.semantic.recall import SemanticRecall
from celeste.memory.semantic.extractor import SemanticExtractor
from celeste.memory.semantic.indexer import SemanticIndexer
from celeste.memory.semantic.learning_repository import LearningRepository
from celeste.memory.semantic.learning import LearningService


def build_assistant(
    user: User,
    memory_manager: MemoryManager,
    provider: LLMProvider,
    embeddings: OllamaEmbeddingProvider,
    learning_provider: LLMProvider | None = None,
    *,
    trace_recorder: TraceRecorder | None = None,
) -> Celeste:

    database = memory_manager.for_user(user.id)

    repository = EpisodicRepository(database)
    embedding_repository = EmbeddingRepository(database)

    search = VectorSearch(database)
    text_search = TextSearch(database, filter_stopwords=True)

    hybrid_search = HybridSearch(
        search,
        text_search,
        vector_weight=2.0,
    )

    planner = QueryPlanner(provider)

    retriever = MemoryRetriever(
        search,
        hybrid_search=hybrid_search,
    )

    context_expander = ContextExpander(
        repository,
        before=2,
        after=2,
    )

    context_selector = ContextSelector(
        context_limit=4,
    )

    memory = MemoryRecall(
        embeddings,
        search,
        planner=planner,
        retriever=retriever,
        context_expander=context_expander,
        context_selector=context_selector,
    )

    indexer = MemoryIndexer(
        embeddings,
        embedding_repository,
    )

    semantic_repository = SemanticRepository(database)

    semantic_embedding_repository = SemanticEmbeddingRepository(
        database
    )

    semantic_evidence = EvidenceRepository(database)

    semantic_search = SemanticHybridSearch(
        SemanticVectorSearch(database),
        SemanticTextSearch(database, filter_stopwords=True),
        vector_weight=2.0,
    )

    semantic_memory = SemanticRecall(
        embeddings,
        semantic_search,
        semantic_evidence,
        temporal_expansion=True,
    )

    learning = None

    if learning_provider is not None:

        semantic_indexer = SemanticIndexer(
            embeddings,
            semantic_embedding_repository,
        )

        learning = LearningService(
            episodic=repository,
            semantic=semantic_repository,
            learning=LearningRepository(database),
            extractor=SemanticExtractor(learning_provider),
            indexer=semantic_indexer,
        )

    return Celeste(
        provider=provider,
        repository=repository,
        memory=memory,
        indexer=indexer,
        memory_limit=5,
        semantic_memory=semantic_memory,
        semantic_memory_limit=5,
        learning=learning,
        trace_recorder=trace_recorder,
        adaptive_semantic_selection=True,
    )