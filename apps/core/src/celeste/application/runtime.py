import asyncio

from dataclasses import dataclass
from functools import partial
from collections.abc import Callable

from celeste.application.factory import build_assistant

from celeste.config.settings import Settings
from celeste.core.assistant import Celeste

from celeste.providers import LLMProvider
from celeste.embeddings.ollama import OllamaEmbeddingProvider

from celeste.storage.central import CentralDatabase

from celeste.memory.manager import MemoryManager

from celeste.users.models import User, UserSetupState
from celeste.users.repository import UserRepository
from celeste.users.service import UserService


@dataclass(frozen=True, slots=True)
class UserSession:

    user: User
    assistant: Celeste


class ApplicationRuntime:

    def __init__(
        self,
        user_service: UserService,
        assistant_factory: Callable[[User], Celeste],
    ) -> None:

        self._user_service = user_service
        self._assistant_factory = assistant_factory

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

    async def respond(
        self,
        message: str,
    ) -> str:

        async with self._lock:

            self._ensure_open()

            if self._session is None:
                raise RuntimeError(
                    "No active user"
                )

            message = message.strip()

            if not message:
                raise ValueError(
                    "Message cannot be empty"
                )

            return await self._session.assistant.respond(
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
) -> ApplicationRuntime:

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

    assistant_factory = partial(
        build_assistant,
        memory_manager=memory_manager,
        provider=provider,
        embeddings=embeddings,
        learning_provider=learning_provider,
    )

    return ApplicationRuntime(
        user_service=user_service,
        assistant_factory=assistant_factory,
    )