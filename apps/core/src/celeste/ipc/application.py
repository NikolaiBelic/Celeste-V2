from dataclasses import asdict
from typing import Any

from celeste.application.runtime import (
    ApplicationRuntime,
    MAX_HISTORY_LIMIT,
    NoActiveUserError,
    SessionMismatchError,
    CognitionUnavailableError,
    LabPermissionError,
)

from celeste.application.inference_settings import (
    InferenceSettingsUnavailableError,
    InferenceSettingsPermissionError,
)

from celeste.providers.catalog import (
    ModelCatalogUnavailableError,
)

from celeste.lab.replay import ReplayUnavailableError

from celeste.lab.comparison import (
    validate_comparison_thinking,
)
from celeste.lab.source import ReplaySourceNotFoundError
from celeste.lab.validation import ExperimentIntegrityError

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


def _read_string_param(
    params: dict[str, Any],
    name: str,
) -> str:

    value = params.get(name)

    if (
        not isinstance(value, str)
        or not value.strip()
    ):

        raise IpcMethodError(
            "INVALID_PARAMS",
            f"{name} must be a non-empty string",
        )

    return value.strip()


def _require_string_param(
    params: dict[str, Any],
    name: str,
) -> str:

    if set(params) != {name}:

        raise IpcMethodError(
            "INVALID_PARAMS",
            f"Expected parameter: {name}",
        )

    return _read_string_param(
        params,
        name,
    )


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
            "lab.experiments.run": self.run_experiment,
            "lab.experiments.get": self.get_experiment,
            "lab.experiments.list": self.list_experiments,
            "inference.models.list": (
                self.list_inference_models
            ),
            "inference.settings.get": (
                self.get_inference_settings
            ),
            "inference.settings.update": (
                self.update_inference_settings
            ),
            "users.list": self.list_users,
            "users.select": self.select_user,
            "users.register_initial_admin": (
                self.register_initial_admin
            ),
            "users.register": self.register_user,
            "chat.history": self.chat_history,
            "chat.respond": self.chat_respond,
            "memory.episodic.list": (
                self.list_episodic_memory
            ),
            "memory.semantic.list": (
                self.list_semantic_memory
            ),
            "memory.semantic.evidence": (
                self.list_semantic_evidence
            ),
            "cognition.turns.list": (
                self.list_cognitive_turns
            ),
            "cognition.turns.get": (
                self.get_cognitive_turn
            ),
        }

    async def run_experiment(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        required = {
            "user_id",
            "run_id",
            "turn_id",
            "call_id",
            "models",
        }

        if (
            not required.issubset(params)
            or set(params) - required - {"thinking_by_model"}
        ):

            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected parameters: user_id, run_id, "
                "turn_id, call_id, models",
            )

        user_id = _read_string_param(
            params,
            "user_id",
        )

        run_id = _read_string_param(
            params,
            "run_id",
        )

        turn_id = _read_string_param(
            params,
            "turn_id",
        )

        call_id = _read_string_param(
            params,
            "call_id",
        )

        models = params["models"]

        if (
            not isinstance(models, list)
            or not models
            or any(
                not isinstance(model, str)
                or not model.strip()
                or model != model.strip()
                for model in models
            )
            or len(set(models)) != len(models)
        ):

            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected unique, non-empty model identifiers",
            )

        options = {}

        if "thinking_by_model" in params:

            try:

                options["thinking_by_model"] = (
                    validate_comparison_thinking(
                        models,
                        params["thinking_by_model"],
                    )
                )

            except ValueError as error:

                raise IpcMethodError(
                    "INVALID_PARAMS",
                    str(error),
                ) from error

        comparison = await self._lab_request(
            self._runtime.run_comparison(
                expected_user_id=user_id,
                run_id=run_id,
                turn_id=turn_id,
                call_id=call_id,
                models=models,
                **options,
            )
        )

        return {
            "user_id": comparison.experiment.user_id,
            "experiment_id": (
                comparison.experiment.experiment_id
            ),
            "completed_count": comparison.completed_count,
            "failed_count": comparison.failed_count,
        }

    async def list_experiments(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        if set(params) != {
            "user_id",
            "limit",
            "before_experiment_id",
        }:

            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected parameters: user_id, "
                "limit, before_experiment_id",
            )

        user_id = _read_string_param(
            params,
            "user_id",
        )

        return await self._lab_request(
            self._runtime.list_experiments(
                expected_user_id=user_id,
                limit=params["limit"],
                before_experiment_id=(
                    params["before_experiment_id"]
                ),
            )
        )

    async def get_experiment(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        if set(params) != {
            "user_id",
            "experiment_id",
        }:

            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected parameters: user_id, experiment_id",
            )

        user_id = _read_string_param(
            params,
            "user_id",
        )

        experiment_id = _read_string_param(
            params,
            "experiment_id",
        )

        return await self._lab_request(
            self._runtime.get_experiment(
                expected_user_id=user_id,
                experiment_id=experiment_id,
            )
        )

    @staticmethod
    async def _lab_request(operation):

        try:

            return await operation

        except NoActiveUserError as error:

            raise IpcMethodError(
                "NO_ACTIVE_USER",
                str(error),
            ) from error

        except SessionMismatchError as error:

            raise IpcMethodError(
                "SESSION_MISMATCH",
                str(error),
            ) from error

        except LabPermissionError as error:

            raise IpcMethodError(
                "FORBIDDEN",
                str(error),
            ) from error

        except ReplayUnavailableError as error:

            raise IpcMethodError(
                "LAB_UNAVAILABLE",
                str(error),
            ) from error


        except ExperimentIntegrityError as error:

            raise IpcMethodError(
                "EXPERIMENT_INVALID",
                "Experiment file failed integrity validation",
            ) from error

        except (
            ReplaySourceNotFoundError,
            FileNotFoundError,
        ) as error:

            raise IpcMethodError(
                "NOT_FOUND",
                "Experiment or inference source was not found",
            ) from error

        except ValueError as error:

            raise IpcMethodError(
                "INVALID_PARAMS",
                str(error),
            ) from error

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

    async def list_inference_models(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        user_id = _require_string_param(
            params,
            "user_id",
        )

        return await self._inference_settings_request(
            self._runtime.list_inference_models(
                expected_user_id=user_id
            )
        )

    async def get_inference_settings(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        user_id = _require_string_param(
            params,
            "user_id",
        )

        return await self._inference_settings_request(
            self._runtime.get_inference_settings(
                expected_user_id=user_id
            )
        )

    async def update_inference_settings(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        if set(params) != {
            "user_id",
            "config",
        }:

            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected parameters: user_id, config",
            )

        user_id = _read_string_param(
            params,
            "user_id",
        )

        config = params["config"]

        if not isinstance(config, dict):

            raise IpcMethodError(
                "INVALID_PARAMS",
                "Configuration must be an object",
            )

        return await self._inference_settings_request(
            self._runtime.update_inference_settings(
                expected_user_id=user_id,
                payload=config,
            )
        )

    @staticmethod
    async def _inference_settings_request(
        operation,
    ) -> dict[str, Any]:

        try:

            status = await operation

        except NoActiveUserError as error:

            raise IpcMethodError(
                "NO_ACTIVE_USER",
                str(error),
            ) from error

        except SessionMismatchError as error:

            raise IpcMethodError(
                "SESSION_MISMATCH",
                str(error),
            ) from error

        except InferenceSettingsPermissionError as error:

            raise IpcMethodError(
                "FORBIDDEN",
                str(error),
            ) from error

        except ModelCatalogUnavailableError as error:

            raise IpcMethodError(
                "MODEL_CATALOG_UNAVAILABLE",
                str(error),
            ) from error

        except InferenceSettingsUnavailableError as error:

            raise IpcMethodError(
                "SETTINGS_UNAVAILABLE",
                str(error),
            ) from error

        except ValueError as error:

            raise IpcMethodError(
                "INVALID_PARAMS",
                str(error),
            ) from error

        return status.to_dict()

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

    async def chat_history(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        if set(params) != {"user_id", "limit"}:

            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected parameters: user_id, limit",
            )

        user_id = _read_string_param(
            params,
            "user_id",
        )

        limit = params["limit"]

        if (
            type(limit) is not int
            or not 1 <= limit <= MAX_HISTORY_LIMIT
        ):

            raise IpcMethodError(
                "INVALID_PARAMS",
                f"History limit must be between "
                f"1 and {MAX_HISTORY_LIMIT}",
            )

        try:

            messages = await self._runtime.get_history(
                expected_user_id=user_id,
                limit=limit,
            )

        except NoActiveUserError as error:

            raise IpcMethodError(
                "NO_ACTIVE_USER",
                str(error),
            ) from error

        except SessionMismatchError as error:

            raise IpcMethodError(
                "SESSION_MISMATCH",
                str(error),
            ) from error

        return {
            "user_id": user_id,
            "messages": [
                asdict(message)
                for message in messages
            ],
        }

    async def chat_respond(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        if set(params) != {"user_id", "message"}:

            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected parameters: user_id, message",
            )

        user_id = _read_string_param(
            params,
            "user_id",
        )

        message = _read_string_param(
            params,
            "message",
        )

        try:

            response = await self._runtime.respond(
                message,
                expected_user_id=user_id,
            )

        except NoActiveUserError as error:

            raise IpcMethodError(
                "NO_ACTIVE_USER",
                str(error),
            ) from error

        except SessionMismatchError as error:

            raise IpcMethodError(
                "SESSION_MISMATCH",
                str(error),
            ) from error

        return {
            "user_id": user_id,
            "response": response,
        }

    async def list_episodic_memory(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        if set(params) != {
            "user_id",
            "limit",
            "before_id",
            "role",
        }:
            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected parameters: "
                "user_id, limit, before_id, role",
            )

        user_id = _read_string_param(
            params,
            "user_id",
        )

        try:

            page = (
                await self._runtime.inspect_episodic_memory(
                    expected_user_id=user_id,
                    limit=params["limit"],
                    before_id=params["before_id"],
                    role=params["role"],
                )
            )

        except NoActiveUserError as error:

            raise IpcMethodError(
                "NO_ACTIVE_USER",
                str(error),
            ) from error

        except SessionMismatchError as error:

            raise IpcMethodError(
                "SESSION_MISMATCH",
                str(error),
            ) from error

        except ValueError as error:

            raise IpcMethodError(
                "INVALID_PARAMS",
                str(error),
            ) from error

        return asdict(page)

    async def list_semantic_memory(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        if set(params) != {
            "user_id",
            "limit",
            "before_id",
        }:
            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected parameters: "
                "user_id, limit, before_id",
            )

        user_id = _read_string_param(
            params,
            "user_id",
        )

        try:

            page = (
                await self._runtime.inspect_semantic_memory(
                    expected_user_id=user_id,
                    limit=params["limit"],
                    before_id=params["before_id"],
                )
            )

        except NoActiveUserError as error:

            raise IpcMethodError(
                "NO_ACTIVE_USER",
                str(error),
            ) from error

        except SessionMismatchError as error:

            raise IpcMethodError(
                "SESSION_MISMATCH",
                str(error),
            ) from error

        except ValueError as error:

            raise IpcMethodError(
                "INVALID_PARAMS",
                str(error),
            ) from error

        return asdict(page)

    async def list_semantic_evidence(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        if set(params) != {
            "user_id",
            "observation_id",
            "limit",
            "after_id",
        }:
            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected parameters: "
                "user_id, observation_id, limit, after_id",
            )

        user_id = _read_string_param(
            params,
            "user_id",
        )

        try:

            page = (
                await self._runtime.inspect_semantic_evidence(
                    expected_user_id=user_id,
                    observation_id=params["observation_id"],
                    limit=params["limit"],
                    after_id=params["after_id"],
                )
            )

        except NoActiveUserError as error:

            raise IpcMethodError(
                "NO_ACTIVE_USER",
                str(error),
            ) from error

        except SessionMismatchError as error:

            raise IpcMethodError(
                "SESSION_MISMATCH",
                str(error),
            ) from error

        except ValueError as error:

            raise IpcMethodError(
                "INVALID_PARAMS",
                str(error),
            ) from error

        except LookupError as error:

            raise IpcMethodError(
                "NOT_FOUND",
                str(error),
            ) from error

        return asdict(page)



    async def list_cognitive_turns(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        if set(params) != {
            "user_id",
            "limit",
            "before_turn_id",
        }:

            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected parameters: "
                "user_id, limit, before_turn_id",
            )

        user_id = _read_string_param(
            params,
            "user_id",
        )

        try:

            page = (
                await self._runtime.inspect_cognitive_turns(
                    expected_user_id=user_id,
                    limit=params["limit"],
                    before_turn_id=params["before_turn_id"],
                )
            )

        except NoActiveUserError as error:

            raise IpcMethodError(
                "NO_ACTIVE_USER",
                str(error),
            ) from error

        except SessionMismatchError as error:

            raise IpcMethodError(
                "SESSION_MISMATCH",
                str(error),
            ) from error

        except CognitionUnavailableError as error:

            raise IpcMethodError(
                "COGNITION_UNAVAILABLE",
                str(error),
            ) from error

        except ValueError as error:

            raise IpcMethodError(
                "INVALID_PARAMS",
                str(error),
            ) from error

        except LookupError as error:

            raise IpcMethodError(
                "NOT_FOUND",
                str(error),
            ) from error

        return asdict(page)

    async def get_cognitive_turn(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        if set(params) != {
            "user_id",
            "turn_id",
            "limit",
            "after_index",
        }:

            raise IpcMethodError(
                "INVALID_PARAMS",
                "Expected parameters: "
                "user_id, turn_id, limit, after_index",
            )

        user_id = _read_string_param(
            params,
            "user_id",
        )

        turn_id = _read_string_param(
            params,
            "turn_id",
        )

        try:

            page = (
                await self._runtime.inspect_cognitive_events(
                    expected_user_id=user_id,
                    turn_id=turn_id,
                    limit=params["limit"],
                    after_index=params["after_index"],
                )
            )

        except NoActiveUserError as error:

            raise IpcMethodError(
                "NO_ACTIVE_USER",
                str(error),
            ) from error

        except SessionMismatchError as error:

            raise IpcMethodError(
                "SESSION_MISMATCH",
                str(error),
            ) from error

        except CognitionUnavailableError as error:

            raise IpcMethodError(
                "COGNITION_UNAVAILABLE",
                str(error),
            ) from error

        except ValueError as error:

            raise IpcMethodError(
                "INVALID_PARAMS",
                str(error),
            ) from error

        except LookupError as error:

            raise IpcMethodError(
                "NOT_FOUND",
                str(error),
            ) from error

        return asdict(page)


def create_application_server(
    runtime: ApplicationRuntime,
) -> IpcServer:

    handlers = ApplicationHandlers(runtime)

    return IpcServer(
        methods=handlers.methods(),
        on_close=runtime.close,
    )
