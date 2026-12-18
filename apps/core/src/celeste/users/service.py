from celeste.memory.manager import MemoryManager
from celeste.users.models import User, UserSetupState
from celeste.users.repository import UserRepository


class UserService:

    def __init__(
        self,
        repository: UserRepository,
        memory_manager: MemoryManager,
    ) -> None:

        self.repository = repository
        self.memory_manager = memory_manager

    def get_setup_state(self) -> UserSetupState:
        return self.repository.get_setup_state()

    def register_initial_admin(
        self,
        display_name: str,
    ) -> User:

        display_name = self._normalize_display_name(
            display_name
        )

        user = self.repository.create_initial_admin(
            display_name
        )

        self.memory_manager.provision(user.id)

        return user

    def register_user(
        self,
        display_name: str,
    ) -> User:

        display_name = self._normalize_display_name(
            display_name
        )

        user = self.repository.create(display_name)

        self.memory_manager.provision(user.id)

        return user

    def get_user(
        self,
        user_id: str,
    ) -> User | None:

        return self.repository.get(user_id)

    def list_users(self) -> list[User]:

        return self.repository.get_all()

    @staticmethod
    def _normalize_display_name(
        display_name: str,
    ) -> str:

        display_name = display_name.strip()

        if not display_name:
            raise ValueError(
                "Display name cannot be empty"
            )

        return display_name