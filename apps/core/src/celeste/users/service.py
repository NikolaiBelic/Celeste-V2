
from celeste.users.models import User, UserSetupState
from celeste.users.repository import UserRepository


class UserService:

    def __init__(
        self,
        repository: UserRepository,
    ) -> None:

        self.repository = repository

    def get_setup_state(self) -> UserSetupState:

        return self.repository.get_setup_state()

    def register_initial_admin(
        self,
        display_name: str,
    ) -> User:

        display_name = display_name.strip()

        if not display_name:
            raise ValueError(
                "Display name cannot be empty"
            )

        return self.repository.create_initial_admin(
            display_name
        )

    def get_user(
        self,
        user_id: int,
    ) -> User | None:

        return self.repository.get(user_id)
