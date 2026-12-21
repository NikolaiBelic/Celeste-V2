import asyncio

from dataclasses import dataclass
from functools import partial
from collections.abc import Callable
from typing import Any, Literal

from celeste.application.factory import build_assistant

from celeste.application.inference_settings import (
    InferenceSettingsService,
    InferenceSettingsStatus,
    InferenceSettingsUnavailableError,
    InferenceSettingsPermissionError,
)

from celeste.config.settings import Settings
from celeste.core.assistant import Celeste
from celeste.diagnostics.tracing import TraceRecorder
from celeste.diagnostics.reader import TraceReader
from celeste.diagnostics.inspection import (
    CognitiveInspector,
    CognitiveTurnPage,
    CognitiveEventPage,
)

from celeste.lab.comparison import (
    ComparisonService,
    ComparisonResult,
)

from celeste.lab.replay import ReplayUnavailableError
from celeste.lab.source import ReplaySourceReader

from celeste.providers import LLMProvider
from celeste.providers.catalog import ModelCatalog
from celeste.embeddings.ollama import OllamaEmbeddingProvider

from celeste.storage.central import CentralDatabase

from celeste.memory.manager import MemoryManager

from celeste.users.models import User, UserSetupState
from celeste.users.repository import UserRepository
from celeste.users.service import UserService

from celeste.memory.inspection.episodic import (
    EpisodicInspector,
    EpisodicInspectionPage,
    MessageRole,
)


from celeste.memory.inspection.semantic import (
    SemanticInspector,
    SemanticInspectionPage,
    EvidencePage,
)


MAX_HISTORY_LIMIT = 200


class NoActiveUserError(RuntimeError):
    pass


class SessionMismatchError(RuntimeError):
    pass


class CognitionUnavailableError(RuntimeError):
    pass


class LabPermissionError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ChatMessage:

    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: str


@dataclass(frozen=True, slots=True)
class UserSession:

    user: User
    assistant: Celeste


class ApplicationRuntime:

    def __init__(
        self,
        user_service: UserService,
        assistant_factory: Callable[[User], Celeste],
        trace_reader: TraceReader | None = None,
        inference_settings: InferenceSettingsService | None = None,
        comparison_service: ComparisonService | None = None,
    ) -> None:

        self._user_service = user_service
        self._assistant_factory = assistant_factory
        self._trace_reader = trace_reader
        self._inference_settings = inference_settings
        self._comparison_service = comparison_service

        self._session: UserSession | None = None

        self._closed = False
        self._lock = asyncio.Lock()

    @property
    def active_user(self) -> User | None:

        if self._session is None:
            return None

        return self._session.user

    @property
    def is_closed(self) -> bool:

        return self._closed

    def _ensure_open(self) -> None:

        if self._closed:

            raise RuntimeError(
                "Application runtime is closed"
            )

    def _require_session(
        self,
        expected_user_id: str | None = None,
    ) -> UserSession:

        self._ensure_open()

        if self._session is None:

            raise NoActiveUserError(
                "No active user"
            )

        if (
            expected_user_id is not None
            and self._session.user.id != expected_user_id
        ):

            raise SessionMismatchError(
                "Expected user does not match active session"
            )

        return self._session

    def get_setup_state(self) -> UserSetupState:

        self._ensure_open()

        return self._user_service.get_setup_state()

    def list_users(self) -> list[User]:

        self._ensure_open()

        return self._user_service.list_users()

    async def register_initial_admin(
        self,
        display_name: str,
    ) -> User:

        async with self._lock:

            self._ensure_open()

            return self._user_service.register_initial_admin(
                display_name
            )

    async def register_user(
        self,
        display_name: str,
    ) -> User:

        async with self._lock:

            self._ensure_open()

            if (
                self._session is None
                or not self._session.user.is_admin
            ):
                raise RuntimeError(
                    "An active administrator is required"
                )

            return self._user_service.register_user(
                display_name
            )

    async def select_user(
        self,
        user_id: str,
    ) -> User:

        async with self._lock:

            self._ensure_open()

            if (
                self.get_setup_state()
                != UserSetupState.READY
            ):
                raise RuntimeError(
                    "Application setup is not ready"
                )

            user = self._user_service.get_user(
                user_id
            )

            if user is None:
                raise LookupError(
                    "User not found"
                )

            if self._session is not None:

                if self._session.user.id == user.id:
                    return self._session.user

                await self._session.assistant.flush_learning()

            assistant = self._assistant_factory(user)

            if assistant.user_id != user.id:

                raise ValueError(
                    "Assistant does not belong to selected user"
                )

            self._session = UserSession(
                user=user,
                assistant=assistant,
            )

            return user

    async def get_history(
        self,
        expected_user_id: str,
        limit: int = 50,
    ) -> list[ChatMessage]:

        async with self._lock:

            session = self._require_session(
                expected_user_id
            )

            if (
                type(limit) is not int
                or not 1 <= limit <= MAX_HISTORY_LIMIT
            ):

                raise ValueError(
                    f"History limit must be between "
                    f"1 and {MAX_HISTORY_LIMIT}"
                )

            messages = (
                session.assistant.repository.get_recent_messages(
                    limit=limit
                )
            )

            return [
                ChatMessage(**message)
                for message in messages
            ]

    async def inspect_episodic_memory(
        self,
        expected_user_id: str,
        *,
        limit: int = 50,
        before_id: int | None = None,
        role: MessageRole | None = None,
    ) -> EpisodicInspectionPage:

        async with self._lock:

            session = self._require_session(
                expected_user_id
            )

            database = (
                session.assistant.repository.database
            )

            inspector = EpisodicInspector(
                database
            )

            return inspector.get_page(
                limit=limit,
                before_id=before_id,
                role=role,
            )


    async def inspect_semantic_memory(
        self,
        expected_user_id: str,
        *,
        limit: int = 50,
        before_id: int | None = None,
    ) -> SemanticInspectionPage:

        async with self._lock:

            session = self._require_session(
                expected_user_id
            )

            inspector = SemanticInspector(
                session.assistant.repository.database
            )

            return inspector.get_page(
                limit=limit,
                before_id=before_id,
            )

    async def inspect_semantic_evidence(
        self,
        expected_user_id: str,
        observation_id: int,
        *,
        limit: int = 50,
        after_id: int | None = None,
    ) -> EvidencePage:

        async with self._lock:

            session = self._require_session(
                expected_user_id
            )

            inspector = SemanticInspector(
                session.assistant.repository.database
            )

            return inspector.get_evidence_page(
                observation_id,
                limit=limit,
                after_id=after_id,
            )


    def _cognitive_inspector(
        self,
        expected_user_id: str,
    ) -> CognitiveInspector:

        session = self._require_session(
            expected_user_id
        )

        if self._trace_reader is None:

            raise CognitionUnavailableError(
                "Cognitive inspection is unavailable"
            )

        return CognitiveInspector(
            self._trace_reader,
            session.user.id,
        )

    async def inspect_cognitive_turns(
        self,
        expected_user_id: str,
        *,
        limit: int = 20,
        before_turn_id: str | None = None,
    ) -> CognitiveTurnPage:

        async with self._lock:

            inspector = self._cognitive_inspector(
                expected_user_id
            )

            return await asyncio.to_thread(
                inspector.list_turns,
                limit=limit,
                before_turn_id=before_turn_id,
            )

    async def inspect_cognitive_events(
        self,
        expected_user_id: str,
        turn_id: str,
        *,
        limit: int = 10,
        after_index: int = 0,
    ) -> CognitiveEventPage:

        async with self._lock:

            inspector = self._cognitive_inspector(
                expected_user_id
            )

            return await asyncio.to_thread(
                inspector.get_turn,
                turn_id,
                limit=limit,
                after_index=after_index,
            )

    def _require_inference_settings(
        self,
        expected_user_id: str,
    ) -> InferenceSettingsService:

        session = self._require_session(
            expected_user_id
        )

        if self._inference_settings is None:

            raise InferenceSettingsUnavailableError(
                "Inference settings are unavailable"
            )

        if not session.user.is_admin:

            raise InferenceSettingsPermissionError(
                "An active administrator is required"
            )

        return self._inference_settings

    async def get_inference_settings(
        self,
        expected_user_id: str,
    ) -> InferenceSettingsStatus:

        async with self._lock:

            service = self._require_inference_settings(
                expected_user_id
            )

            return service.get()

    async def list_inference_models(
        self,
        expected_user_id: str,
    ) -> ModelCatalog:

        async with self._lock:

            service = self._require_inference_settings(
                expected_user_id
            )

            return await service.list_models()

    async def update_inference_settings(
        self,
        expected_user_id: str,
        payload: dict[str, Any],
    ) -> InferenceSettingsStatus:

        async with self._lock:

            service = self._require_inference_settings(
                expected_user_id
            )

            return service.update(payload)

    def _require_lab(
        self,
        expected_user_id: str,
    ) -> tuple[UserSession, ComparisonService]:

        session = self._require_session(
            expected_user_id
        )

        if self._comparison_service is None:

            raise ReplayUnavailableError(
                "Experimental laboratory is unavailable"
            )

        if not session.user.is_admin:

            raise LabPermissionError(
                "An active administrator is required"
            )

        return session, self._comparison_service

    async def run_comparison(
        self,
        expected_user_id: str,
        run_id: str,
        turn_id: str,
        call_id: str,
        models: list[str],
        *,
        thinking_by_model: dict | None = None,
    ) -> ComparisonResult:

        async with self._lock:

            session, service = self._require_lab(
                expected_user_id
            )

            if self._trace_reader is None:

                raise ReplayUnavailableError(
                    "Cognitive trace reader is unavailable"
                )

            reader = ReplaySourceReader(
                self._trace_reader
            )

            source = await asyncio.to_thread(
                reader.get,
                session.user.id,
                run_id,
                turn_id,
                call_id,
            )

            await session.assistant.flush_learning()

            options = (
                {"thinking_by_model": thinking_by_model}
                if thinking_by_model is not None
                else {}
            )

            return await service.compare(
                source,
                models,
                **options,
            )

    async def list_experiments(
        self,
        expected_user_id: str,
        *,
        limit: int = 20,
        before_experiment_id: str | None = None,
    ) -> dict[str, Any]:

        async with self._lock:

            session, service = self._require_lab(
                expected_user_id
            )

            return await asyncio.to_thread(
                service.list_experiments,
                session.user.id,
                limit=limit,
                before_experiment_id=before_experiment_id,
            )

    async def get_experiment(
        self,
        expected_user_id: str,
        experiment_id: str,
    ) -> dict[str, Any]:

        async with self._lock:

            session, service = self._require_lab(
                expected_user_id
            )

            return await asyncio.to_thread(
                service.get_experiment,
                session.user.id,
                experiment_id,
            )

    async def respond(
        self,
        message: str,
        *,
        expected_user_id: str | None = None,
    ) -> str:

        async with self._lock:

            session = self._require_session(
                expected_user_id
            )

            message = message.strip()

            if not message:
                raise ValueError(
                    "Message cannot be empty"
                )

            return await session.assistant.respond(
                message
            )

    async def close(self) -> None:

        async with self._lock:

            if self._closed:
                return

            if self._session is not None:

                await self._session.assistant.flush_learning()

            self._session = None
            self._closed = True


def create_runtime(
    settings: Settings,
    provider: LLMProvider,
    embeddings: OllamaEmbeddingProvider,
    learning_provider: LLMProvider | None = None,
    *,
    inference_settings: InferenceSettingsService | None = None,
    comparison_service: ComparisonService | None = None,
) -> ApplicationRuntime:

    if inference_settings is not None and not settings.is_dev:

        raise ValueError(
            "Inference settings management is only enabled in DEV"
        )

    if comparison_service is not None and not settings.is_dev:

        raise ValueError(
            "Experimental laboratory is only enabled in DEV"
        )

    database = CentralDatabase(
        settings.database_path
    )

    database.initialize()

    user_repository = UserRepository(database)

    memory_manager = MemoryManager(
        database,
        settings.memory_dir,
    )

    user_service = UserService(
        user_repository,
        memory_manager,
    )

    trace_recorder = (
        TraceRecorder(settings.trace_dir)
        if settings.trace_enabled
        else None
    )

    assistant_factory = partial(
        build_assistant,
        memory_manager=memory_manager,
        provider=provider,
        embeddings=embeddings,
        learning_provider=learning_provider,
        trace_recorder=trace_recorder,
    )

    return ApplicationRuntime(
        user_service=user_service,
        assistant_factory=assistant_factory,
        inference_settings=inference_settings,
        comparison_service=comparison_service,
        trace_reader=(
            TraceReader(settings.trace_dir)
            if settings.is_dev
            else None
        ),
    )
