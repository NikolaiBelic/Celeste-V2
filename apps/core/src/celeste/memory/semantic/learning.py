import asyncio

from time import perf_counter

from celeste.diagnostics.context import (
    get_user_trace,
    trace_scope,
)

from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.learning_repository import LearningRepository
from celeste.memory.semantic.extractor import SemanticExtractor
from celeste.memory.semantic.indexer import SemanticIndexer


class LearningService:

    def __init__(
        self,
        episodic: EpisodicRepository,
        semantic: SemanticRepository,
        learning: LearningRepository,
        extractor: SemanticExtractor,
        indexer: SemanticIndexer,
        context_limit: int = 20,
    ) -> None:

        if context_limit < 0:

            raise ValueError(
                "Learning context limit must be non-negative"
            )

        self.episodic = episodic
        self.semantic = semantic
        self.learning = learning
        self.extractor = extractor
        self.indexer = indexer

        self.database = episodic.database

        self.context_limit = context_limit

        self._lock = asyncio.Lock()

        self._validate_components()

    def _validate_components(self) -> None:

        databases = [
            self.episodic.database,
            self.semantic.database,
            self.learning.database,
            self.indexer.repository.database,
        ]

        for database in databases:

            if (
                database.user_id != self.database.user_id
                or database.path != self.database.path
            ):

                raise ValueError(
                    "Learning components must use "
                    "the same memory database"
                )

    async def learn(
        self,
        message_id: int,
    ) -> dict:

        async with self._lock:

            self._validate_components()

            trace = get_user_trace(
                self.database.user_id
            )

            with trace_scope(trace):

                return await self._learn(message_id)

    async def _learn(
        self,
        message_id: int,
    ) -> dict:

        trace = get_user_trace(
            self.database.user_id
        )

        result = self.learning.get_result(
            message_id
        )

        if trace is not None:

            trace.emit(
                "learning.result.checked",
                {
                    "message_id": message_id,
                    "already_processed": (
                        result is not None
                    ),
                    "existing_result": result,
                },
            )

        if result is None:

            context = self.episodic.get_message_context(
                message_id,
                before=self.context_limit,
                after=0,
            )

            if not context:

                if trace is not None:
                    trace.emit(
                        "learning.source.missing",
                        {
                            "message_id": message_id,
                        },
                    )

                raise ValueError(
                    "Source message not found"
                )

            source = context[-1]
            previous_messages = context[:-1]

            if trace is not None:

                trace.emit(
                    "learning.context",
                    {
                        "message_id": message_id,
                        "context_limit": (
                            self.context_limit
                        ),
                        "source": source,
                        "previous_messages": (
                            previous_messages
                        ),
                    },
                )

            observation = await self.extractor.extract(
                source,
                context=previous_messages,
            )

            if trace is not None:

                trace.emit(
                    "learning.persistence.started",
                    {
                        "message_id": message_id,
                        "candidate": observation,
                    },
                )

            try:

                result = self.learning.record_result(
                    message_id,
                    observation,
                )

            except Exception as error:

                if trace is not None:

                    trace.emit(
                        "learning.persistence.failed",
                        {
                            "message_id": message_id,
                            "error_type": (
                                type(error).__name__
                            ),
                            "error": str(error),
                        },
                    )

                raise

        observation_id = result[
            "semantic_observations_id"
        ]

        if observation_id is not None:

            observation = self.semantic.get_observation(
                observation_id
            )

            if observation is None:

                raise RuntimeError(
                    "Learned observation not found"
                )

            started = perf_counter()

            if trace is not None:

                trace.emit(
                    "learning.indexing.started",
                    {
                        "message_id": message_id,
                        "observation": observation,
                    },
                )

            try:

                await self.indexer.index(
                    observation_id,
                    observation["content"],
                )

            except Exception as error:

                if trace is not None:

                    trace.emit(
                        "learning.indexing.failed",
                        {
                            "message_id": message_id,
                            "observation_id": (
                                observation_id
                            ),
                            "error_type": (
                                type(error).__name__
                            ),
                            "error": str(error),
                            "duration_ms": (
                                perf_counter() - started
                            ) * 1000,
                        },
                    )

                raise

            if trace is not None:

                trace.emit(
                    "learning.indexing.completed",
                    {
                        "message_id": message_id,
                        "observation_id": observation_id,
                        "duration_ms": (
                            perf_counter() - started
                        ) * 1000,
                    },
                )

        elif trace is not None:

            trace.emit(
                "learning.indexing.skipped",
                {
                    "message_id": message_id,
                    "reason": "no_observation",
                },
            )

        return result
