from asyncio import Lock
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import Any

from celeste.application.inference_settings import (
    validate_desktop_inference,
)

from celeste.config.inference import (
    OllamaInferenceConfig,
    validate_thinking,
)
from celeste.config.settings import Settings

from celeste.diagnostics.inference import (
    inference_capture_scope,
    inference_scope,
)

from celeste.providers import create_provider
from celeste.providers.catalog import OllamaModelCatalog

from celeste.lab.capture import InferenceCapture
from celeste.lab.source import (
    ReplaySource,
    InvalidReplaySourceError,
)


class ReplayUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ReplayResult:

    user_id: str
    run_id: str
    turn_id: str
    call_id: str

    provider: str
    model: str
    purpose: str

    status: str
    error_type: str | None

    events: list[dict[str, Any]]


def prepare_ollama_request(
    source: ReplaySource,
) -> tuple[list[dict], dict]:

    if source.provider != "ollama":

        raise InvalidReplaySourceError(
            "Only Ollama source requests are supported"
        )

    payload = source.request["payload"]

    messages = payload.get("messages")

    if not isinstance(messages, list) or not messages:

        raise InvalidReplaySourceError(
            "Inference messages are missing"
        )

    prepared_messages = []

    for message in messages:

        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] not in (
                "system",
                "user",
                "assistant",
            )
            or not isinstance(message["content"], str)
        ):

            raise InvalidReplaySourceError(
                "Unsupported inference message"
            )

        prepared_messages.append(dict(message))

    if "think" not in payload:

        raise InvalidReplaySourceError(
            "Missing thinking configuration"
        )

    think = payload["think"]

    try:

        validate_thinking(think)

    except ValueError as error:

        raise InvalidReplaySourceError(
            "Unsupported thinking configuration"
        ) from error

    options = payload.get("options")

    if not isinstance(options, dict):

        raise InvalidReplaySourceError(
            "Inference options are missing"
        )

    supported_options = {
        "temperature",
        "num_ctx",
        "num_predict",
    }

    if set(options) - supported_options:

        raise InvalidReplaySourceError(
            "Unsupported inference options"
        )

    temperature = options.get("temperature")

    if (
        type(temperature) not in (int, float)
        or temperature < 0
    ):

        raise InvalidReplaySourceError(
            "Invalid inference temperature"
        )

    try:

        if not isfinite(temperature):

            raise InvalidReplaySourceError(
                "Invalid inference temperature"
            )

    except OverflowError as error:

        raise InvalidReplaySourceError(
            "Invalid inference temperature"
        ) from error

    prepared_options = {
        "temperature": temperature,
        "think": think,
        "keep_alive": 0,
    }

    for name in (
        "num_ctx",
        "num_predict",
    ):

        if name not in options:
            continue

        value = options[name]

        if type(value) is not int or value <= 0:

            raise InvalidReplaySourceError(
                f"Invalid inference option: {name}"
            )

        prepared_options[name] = value

    if "format" in payload:

        schema = payload["format"]

        if not isinstance(schema, dict) or not schema:

            raise InvalidReplaySourceError(
                "Unsupported inference response schema"
            )

        prepared_options["response_schema"] = deepcopy(schema)

    return prepared_messages, prepared_options


def resolve_replay_thinking(
    requested,
    metadata,
    *,
    explicit=False,
):

    validate_thinking(requested)

    if requested is None:
        return None

    if metadata is None:

        if explicit:

            raise ReplayUnavailableError(
                "Model thinking capabilities unavailable"
            )

        return requested

    if requested not in metadata.values:

        raise ReplayUnavailableError(
            "Thinking configuration is unsupported by model"
        )

    return requested


class ReplayRunner:

    def __init__(
        self,
        settings: Settings,
    ) -> None:

        if not settings.is_dev:

            raise ReplayUnavailableError(
                "Replay is only available in DEV"
            )

        validate_desktop_inference(
            settings.inference
        )

        if not isinstance(
            settings.inference,
            OllamaInferenceConfig,
        ):

            raise ReplayUnavailableError(
                "Only local Ollama replay is supported"
            )

        self._host = settings.inference.host
        self._lock = Lock()

    async def run(
        self,
        source: ReplaySource,
        model: str | None = None,
        *,
        think_override=...,
    ) -> ReplayResult:

        messages, options = prepare_ollama_request(
            source
        )

        selected_model = (
            source.model
            if model is None
            else model
        )

        if (
            not isinstance(selected_model, str)
            or not selected_model.strip()
            or selected_model != selected_model.strip()
        ):

            raise ValueError(
                "Invalid replay model"
            )

        async with self._lock:

            catalog = await OllamaModelCatalog(
                self._host
            ).list_models()

            matches = [
                candidate
                for candidate in catalog.models
                if candidate.name == selected_model
            ]

            if (
                len(matches) != 1
                or not matches[0].selectable
                or "completion" not in matches[0].capabilities
            ):

                raise ReplayUnavailableError(
                    "Replay model is not an installed "
                    "selectable completion model"
                )

            explicit = think_override is not ...

            requested = (
                think_override
                if explicit
                else options["think"]
            )

            options["think"] = resolve_replay_thinking(
                requested,
                matches[0].thinking,
                explicit=explicit,
            )

            response_schema = options.pop("response_schema", None)

            provider = create_provider(
                "ollama",
                model=selected_model,
                host=self._host,
                local_transport=True,
                **options,
            )

            capture = InferenceCapture()

            status = "completed"
            error_type = None

            try:

                with inference_capture_scope(capture):

                    with inference_scope(source.purpose):

                        if response_schema is None:
                            await provider.chat(messages)
                        else:
                            await provider.chat(
                                messages,
                                response_schema=response_schema,
                            )

            except Exception as error:

                status = "failed"
                error_type = type(error).__name__

            finally:

                await provider.close()

            return ReplayResult(
                user_id=source.user_id,
                run_id=source.run_id,
                turn_id=source.turn_id,
                call_id=source.call_id,
                provider="ollama",
                model=selected_model,
                purpose=source.purpose,
                status=status,
                error_type=error_type,
                events=capture.events,
            )
