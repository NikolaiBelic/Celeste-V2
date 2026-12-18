from typing import Any

from celeste.application.runtime import ApplicationRuntime
from celeste.users.models import User

from celeste.ipc.server import (
    IpcMethodError,
    IpcServer,
    MethodHandler,
)


def _serialize_user(
    user: User | None,
) -> dict[str, Any] | None:

    if user is None:
        return None

    return {
        "id": user.id,
        "display_name": user.display_name,
        "is_admin": user.is_admin,
    }


def _require_empty_params(
    params: dict[str, Any],
) -> None:

    if params:
        raise IpcMethodError(
            "INVALID_PARAMS",
            "Method does not accept parameters",
        )


def _require_string_param(
    params: dict[str, Any],
    name: str,
) -> str:

    if set(params) != {name}:

        raise IpcMethodError(
            "INVALID_PARAMS",
            f"Expected parameter: {name}",
        )

    value = params[name]

    if (
        not isinstance(value, str)
        or not value.strip()
    ):

        raise IpcMethodError(
            "INVALID_PARAMS",
            f"{name} must be a non-empty string",
        )

    return value.strip()


class ApplicationHandlers:

    def __init__(
        self,
        runtime: ApplicationRuntime,
    ) -> None:

        self._runtime = runtime

    def methods(
        self,
    ) -> dict[str, MethodHandler]:

        return {
            "application.status": self.status,
            "users.list": self.list_users,
            "users.select": self.select_user,
            "users.register_initial_admin": (
                self.register_initial_admin
            ),
            "users.register": self.register_user,
        }

    async def status(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        _require_empty_params(params)

        return {
            "setup_state": (
                self._runtime.get_setup_state().value
            ),
            "active_user": _serialize_user(
                self._runtime.active_user
            ),
        }

    async def list_users(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        _require_empty_params(params)

        return {
            "users": [
                _serialize_user(user)
                for user in self._runtime.list_users()
            ],
        }

    async def select_user(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        user_id = _require_string_param(
            params,
            "user_id",
        )

        try:

            user = await self._runtime.select_user(
                user_id
            )

        except LookupError as error:

            raise IpcMethodError(
                "NOT_FOUND",
                "User or memory store not found",
            ) from error

        return {
            "user": _serialize_user(user),
        }

    async def register_initial_admin(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        display_name = _require_string_param(
            params,
            "display_name",
        )

        user = await self._runtime.register_initial_admin(
            display_name
        )

        return {
            "user": _serialize_user(user),
        }

    async def register_user(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        display_name = _require_string_param(
            params,
            "display_name",
        )

        user = await self._runtime.register_user(
            display_name
        )

        return {
            "user": _serialize_user(user),
        }


def create_application_server(
    runtime: ApplicationRuntime,
) -> IpcServer:

    handlers = ApplicationHandlers(runtime)

    return IpcServer(
        methods=handlers.methods(),
        on_close=runtime.close,
    )