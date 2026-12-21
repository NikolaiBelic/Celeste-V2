from dataclasses import dataclass
from math import isfinite
from typing import ClassVar, Literal


ThinkingLevel = Literal["low", "medium", "high"]

ThinkingControl = bool | ThinkingLevel | None


def validate_thinking(value: ThinkingControl) -> None:

    if value is None or type(value) is bool:
        return

    if type(value) is str and value in (
        "low",
        "medium",
        "high",
    ):
        return

    raise ValueError("Invalid thinking configuration")


def _validate_model(model: str) -> None:

    if not isinstance(model, str) or not model.strip():

        raise ValueError(
            "Model identifier cannot be empty"
        )


def _validate_temperature(value: float) -> None:

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
    ):

        raise ValueError(
            "Temperature must be a finite non-negative number"
        )


def _validate_positive_integer(
    value: int,
    name: str,
) -> None:

    if type(value) is not int or value <= 0:

        raise ValueError(
            f"{name} must be a positive integer"
        )


@dataclass(frozen=True, slots=True)
class OllamaInferenceConfig:

    provider: ClassVar[str] = "ollama"

    model: str = "gemma4:12b"

    host: str = "http://localhost:11434"

    think: ThinkingControl = False

    num_ctx: int = 8192

    keep_alive: str = "10m"

    conversation_temperature: float = 0.7

    learning_temperature: float = 0.0

    learning_num_predict: int = 2048

    def __post_init__(self) -> None:

        _validate_model(self.model)

        if (
            not isinstance(self.host, str)
            or not self.host.strip()
        ):

            raise ValueError(
                "Ollama host cannot be empty"
            )

        validate_thinking(self.think)

        if (
            not isinstance(self.keep_alive, str)
            or not self.keep_alive.strip()
        ):

            raise ValueError(
                "Keep alive cannot be empty"
            )

        _validate_positive_integer(
            self.num_ctx,
            "Context size",
        )

        _validate_positive_integer(
            self.learning_num_predict,
            "Learning prediction limit",
        )

        _validate_temperature(
            self.conversation_temperature
        )

        _validate_temperature(
            self.learning_temperature
        )


@dataclass(frozen=True, slots=True)
class GeminiInferenceConfig:

    provider: ClassVar[str] = "gemini"

    model: str

    conversation_temperature: float = 0.7

    learning_temperature: float = 0.0

    def __post_init__(self) -> None:

        _validate_model(self.model)

        _validate_temperature(
            self.conversation_temperature
        )

        _validate_temperature(
            self.learning_temperature
        )


InferenceConfig = (
    OllamaInferenceConfig
    | GeminiInferenceConfig
)
