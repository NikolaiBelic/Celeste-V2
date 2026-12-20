import json
import os

from dataclasses import asdict, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import urlsplit

from celeste.config.inference import (
    GeminiInferenceConfig,
    InferenceConfig,
    OllamaInferenceConfig,
)


SCHEMA_VERSION = 1


def _unique_object(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:

    result = {}

    for key, value in pairs:

        if key in result:

            raise ValueError(
                f"Duplicate configuration field: {key}"
            )

        result[key] = value

    return result


def _reject_constant(value: str) -> None:

    raise ValueError(
        f"Invalid JSON constant: {value}"
    )


class InferenceConfigStore:

    def __init__(
        self,
        path: Path,
    ) -> None:

        self.path = Path(path)

    @staticmethod
    def _validate_config(
        config: InferenceConfig,
    ) -> None:

        if not isinstance(
            config,
            (
                OllamaInferenceConfig,
                GeminiInferenceConfig,
            ),
        ):

            raise TypeError(
                "Unsupported inference configuration"
            )

        if isinstance(
            config,
            OllamaInferenceConfig,
        ):

            host = urlsplit(config.host)

            if (
                host.username is not None
                or host.password is not None
                or host.query
                or host.fragment
            ):

                raise ValueError(
                    "Host must not contain credentials "
                    "or URL query parameters"
                )

    @classmethod
    def serialize(
        cls,
        config: InferenceConfig,
    ) -> dict[str, Any]:

        cls._validate_config(config)

        return {
            "schema_version": SCHEMA_VERSION,
            "provider": config.provider,
            **asdict(config),
        }

    @classmethod
    def deserialize(
        cls,
        payload: dict[str, Any],
    ) -> InferenceConfig:

        if not isinstance(payload, dict):

            raise ValueError(
                "Configuration must be a JSON object"
            )

        version = payload.get(
            "schema_version"
        )

        if (
            type(version) is not int
            or version != SCHEMA_VERSION
        ):

            raise ValueError(
                "Unsupported inference configuration version"
            )

        provider = payload.get("provider")

        if provider == "ollama":

            config_type = OllamaInferenceConfig

        elif provider == "gemini":

            config_type = GeminiInferenceConfig

        else:

            raise ValueError(
                "Unsupported inference provider"
            )

        expected_fields = {
            field.name
            for field in fields(config_type)
        }

        supplied_fields = (
            set(payload)
            - {"schema_version", "provider"}
        )

        unknown = (
            supplied_fields - expected_fields
        )

        if unknown:

            raise ValueError(
                "Unknown inference configuration fields: "
                + ", ".join(sorted(unknown))
            )

        missing = (
            expected_fields - supplied_fields
        )

        if missing:

            raise ValueError(
                "Missing inference configuration fields: "
                + ", ".join(sorted(missing))
            )

        config = config_type(
            **{
                key: payload[key]
                for key in expected_fields
            }
        )

        cls._validate_config(config)

        return config

    def load(self) -> InferenceConfig:

        try:

            content = self.path.read_text(
                encoding="utf-8-sig"
            )

        except FileNotFoundError:

            return OllamaInferenceConfig()

        payload = json.loads(
            content,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )

        return self.deserialize(payload)

    def save(
        self,
        config: InferenceConfig,
    ) -> None:

        payload = self.serialize(config)

        content = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        ) + "\n"

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = None

        try:

            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.path.parent,
                prefix=".inference-",
                suffix=".tmp",
                delete=False,
            ) as stream:

                temporary_path = Path(
                    stream.name
                )

                stream.write(content)

                stream.flush()

                os.fsync(stream.fileno())

            os.replace(
                temporary_path,
                self.path,
            )

        finally:

            if temporary_path is not None:

                temporary_path.unlink(
                    missing_ok=True
                )