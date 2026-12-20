import asyncio
import logging

from dataclasses import asdict, dataclass
from typing import Any

from ollama import AsyncClient


logger = logging.getLogger(__name__)


class ModelCatalogUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class InstalledModel:

    name: str

    size_bytes: int | None

    parameter_size: str | None

    quantization: str | None

    capabilities: tuple[str, ...]

    selectable: bool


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
        or bool(getattr(details, "remote_model", None))
        or bool(getattr(details, "remote_host", None))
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

                    details = await client.show(name)

                    raw_capabilities = getattr(
                        details,
                        "capabilities",
                        None,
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