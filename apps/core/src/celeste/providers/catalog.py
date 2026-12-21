import asyncio
import logging

from dataclasses import asdict, dataclass
from typing import Any

import httpx

from ollama import AsyncClient

from celeste.config.inference import (
    ThinkingControl,
    validate_thinking,
)


logger = logging.getLogger(__name__)


class ModelCatalogUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ThinkingCapabilities:

    values: tuple[ThinkingControl, ...]

    default: ThinkingControl


@dataclass(frozen=True, slots=True)
class InstalledModel:

    name: str

    size_bytes: int | None

    parameter_size: str | None

    quantization: str | None

    capabilities: tuple[str, ...]

    selectable: bool

    thinking: ThinkingCapabilities | None = None


@dataclass(frozen=True, slots=True)
class ModelCatalog:

    provider: str

    host: str

    models: tuple[InstalledModel, ...]

    def to_dict(self) -> dict[str, Any]:

        return {
            "provider": self.provider,
            "host": self.host,
            "models": [
                asdict(model)
                for model in self.models
            ],
        }


def _parse_thinking(raw) -> ThinkingCapabilities | None:

    if not isinstance(raw, dict):
        return None

    values = raw.get("values")
    default = raw.get("default")

    if (
        not isinstance(values, list)
        or not values
        or default is None
    ):
        return None

    try:

        for value in values:

            if value is None:
                return None

            validate_thinking(value)

        validate_thinking(default)

    except ValueError:
        return None

    if len(set(values)) != len(values):
        return None

    if default not in values:
        return None

    return ThinkingCapabilities(
        values=tuple(values),
        default=default,
    )


async def _show_model(
    host: str,
    model: str,
) -> dict:

    async with httpx.AsyncClient(
        timeout=5.0,
        follow_redirects=False,
        trust_env=False,
    ) as client:

        response = await client.post(
            f"{host.rstrip('/')}/api/show",
            json={"model": model},
        )

        response.raise_for_status()

        data = response.json()

        if not isinstance(data, dict):
            raise ValueError("Invalid model metadata")

        return data


def _optional_text(value) -> str | None:

    if isinstance(value, str) and value.strip():

        return value

    return None

def _optional_size(value) -> int | None:

    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    ):

        return int(value)

    return None

def _remote_hint(
    name: str,
    model,
    details,
) -> bool:

    normalized = name.casefold()

    return (
        normalized.endswith("-cloud")
        or normalized.endswith(":cloud")
        or bool(getattr(model, "remote_model", None))
        or bool(getattr(model, "remote_host", None))
        or bool(details.get("remote_model"))
        or bool(details.get("remote_host"))
    )


class OllamaModelCatalog:

    def __init__(
        self,
        host: str,
    ) -> None:

        self.host = host

    async def list_models(self) -> ModelCatalog:

        client = AsyncClient(
            host=self.host,
            timeout=5.0,
            follow_redirects=False,
            trust_env=False,
        )

        models = []

        try:

            async with asyncio.timeout(15):

                response = await client.list()

                for model in response.models:

                    name = _optional_text(
                        model.model
                    )

                    if name is None:

                        raise ValueError(
                            "Model identifier is missing"
                        )

                    details = await _show_model(
                        self.host,
                        name,
                    )

                    raw_capabilities = details.get(
                        "capabilities"
                    )

                    capabilities = tuple(
                        sorted({
                            value
                            for value in raw_capabilities
                            if isinstance(value, str)
                        })
                    ) if isinstance(
                        raw_capabilities,
                        (list, tuple),
                    ) else ()

                    model_details = getattr(
                        model,
                        "details",
                        None,
                    )

                    selectable = (
                        "completion" in capabilities
                        and not _remote_hint(
                            name,
                            model,
                            details,
                        )
                    )

                    models.append(
                        InstalledModel(
                            name=name,
                            size_bytes=_optional_size(
                                getattr(model, "size", None)
                            ),
                            parameter_size=_optional_text(
                                getattr(
                                    model_details,
                                    "parameter_size",
                                    None,
                                )
                            ),
                            quantization=_optional_text(
                                getattr(
                                    model_details,
                                    "quantization_level",
                                    None,
                                )
                            ),
                            capabilities=capabilities,
                            selectable=selectable,
                            thinking=_parse_thinking(
                                details.get("thinking")
                            ),
                        )
                    )

        except Exception as error:

            logger.warning(
                "Model catalog unavailable: %s",
                type(error).__name__,
            )

            raise ModelCatalogUnavailableError(
                "Could not retrieve installed Ollama models"
            ) from error

        finally:

            await client.close()

        return ModelCatalog(
            provider="ollama",
            host=self.host,
            models=tuple(
                sorted(
                    models,
                    key=lambda model: model.name,
                )
            ),
        )
