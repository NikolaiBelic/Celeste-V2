from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from celeste.config.inference import (
    InferenceConfig,
    OllamaInferenceConfig,
)

from celeste.config.inference_store import (
    InferenceConfigStore,
)


from celeste.providers.catalog import (
    ModelCatalog,
    OllamaModelCatalog,
)


class InferenceSettingsUnavailableError(RuntimeError):
    pass


class InferenceSettingsPermissionError(RuntimeError):
    pass


def validate_desktop_inference(
    config: InferenceConfig,
) -> None:

    if not isinstance(
        config,
        OllamaInferenceConfig,
    ):

        raise ValueError(
            "Remote inference providers are not enabled"
        )

    host = urlsplit(config.host)

    if (
        host.scheme not in ("http", "https")
        or host.hostname not in (
            "localhost",
            "127.0.0.1",
            "::1",
        )
        or host.username is not None
        or host.password is not None
        or host.path not in ("", "/")
        or host.query
        or host.fragment
    ):

        raise ValueError(
            "Only local Ollama endpoints are enabled"
        )

    if host.port is not None and host.port == 0:

        raise ValueError(
            "Invalid Ollama port"
        )


@dataclass(frozen=True, slots=True)
class InferenceSettingsStatus:

    active: InferenceConfig

    saved: InferenceConfig

    @property
    def restart_required(self) -> bool:

        return self.active != self.saved

    def to_dict(self) -> dict[str, Any]:

        return {
            "active": InferenceConfigStore.serialize(
                self.active
            ),
            "saved": InferenceConfigStore.serialize(
                self.saved
            ),
            "restart_required": self.restart_required,
        }


class InferenceSettingsService:

    def __init__(
        self,
        active: InferenceConfig,
        store: InferenceConfigStore,
    ) -> None:

        validate_desktop_inference(active)

        self._active = active
        self._store = store

    def get(self) -> InferenceSettingsStatus:

        try:

            saved = self._store.load()

        except (
            OSError,
            ValueError,
            TypeError,
            OverflowError,
        ) as error:

            raise InferenceSettingsUnavailableError(
                "Saved inference configuration is unavailable"
            ) from error

        return InferenceSettingsStatus(
            active=self._active,
            saved=saved,
        )

    async def list_models(self) -> ModelCatalog:

        catalog = OllamaModelCatalog(
            host=self._active.host
        )

        return await catalog.list_models()

    def update(
        self,
        payload: dict[str, Any],
    ) -> InferenceSettingsStatus:

        try:

            config = (
                InferenceConfigStore.deserialize(payload)
            )

            validate_desktop_inference(config)

        except (
            TypeError,
            OverflowError,
        ) as error:

            raise ValueError(
                "Invalid inference configuration"
            ) from error

        # Do not silently overwrite an invalid file.
        self.get()

        try:

            self._store.save(config)

        except OSError as error:

            raise InferenceSettingsUnavailableError(
                "Could not save inference configuration"
            ) from error

        return InferenceSettingsStatus(
            active=self._active,
            saved=config,
        )
