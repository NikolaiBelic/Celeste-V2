import asyncio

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

            result = self.learning.get_result(
                message_id
            )

            if result is None:

                context = self.episodic.get_message_context(
                    message_id,
                    before=self.context_limit,
                    after=0,
                )

                if not context:

                    raise ValueError(
                        "Source message not found"
                    )

                source = context[-1]

                previous_messages = context[:-1]

                observation = await self.extractor.extract(
                    source,
                    context=previous_messages,
                )

                result = self.learning.record_result(
                    message_id,
                    observation,
                )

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

                await self.indexer.index(
                    observation_id,
                    observation["content"],
                )

            return result