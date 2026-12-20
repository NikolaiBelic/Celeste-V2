import os

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from celeste.config.inference import (
    InferenceConfig,
    OllamaInferenceConfig,
)


from celeste.config.inference_store import (
    InferenceConfigStore,
)


Environment = Literal["dev", "prod"]

CORE_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True)
class Settings:

    environment: Environment
    data_dir: Path

    trace_enabled: bool = False

    inference: InferenceConfig = field(
        default_factory=OllamaInferenceConfig
    )

    def __post_init__(self) -> None:

        if self.trace_enabled and not self.is_dev:

            raise ValueError(
                "Cognitive tracing is only available in DEV"
            )

    @property
    def is_dev(self) -> bool:
        return self.environment == "dev"

    @property
    def is_prod(self) -> bool:
        return self.environment == "prod"

    @property
    def database_path(self) -> Path:
        filename = (
            "celeste_test.db"
            if self.is_dev
            else "celeste.db"
        )

        return self.data_dir / filename

    @property
    def settings_dir(self) -> Path:
        return self.data_dir / "settings"

    @property
    def inference_path(self) -> Path:
        return self.settings_dir / "inference.json"

    @property
    def memory_dir(self) -> Path:
        return self.data_dir / "memories"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def trace_dir(self) -> Path:
        return self.log_dir / "cognitive"

    @property
    def experiments_dir(self) -> Path:
        return self.data_dir / "experiments"

    @property
    def backup_dir(self) -> Path:
        return self.data_dir / "backups"

    @property
    def log_level(self) -> str:
        return "DEBUG" if self.is_dev else "INFO"


def load_settings() -> Settings:

    load_dotenv(CORE_ROOT / ".env")

    environment = os.getenv(
        "CELESTE_ENV", "dev"
    ).strip().lower()

    if environment not in ("dev", "prod"):
        raise ValueError(
            f"Invalid Celeste environment: {environment}"
        )

    data_root = Path(
        os.getenv(
            "CELESTE_DATA_DIR",
            str(CORE_ROOT / "data"),
        )
    ).expanduser().resolve()

    trace_setting = os.getenv(
        "CELESTE_TRACE_ENABLED", "false"
    ).strip().lower()

    if trace_setting not in (
        "true",
        "false",
        "1",
        "0",
    ):

        raise ValueError(
            "Invalid CELESTE_TRACE_ENABLED value"
        )

    settings = Settings(
        environment=environment,
        data_dir=data_root / environment,
        trace_enabled=trace_setting in ("true", "1"),
    )

    store = InferenceConfigStore(
        settings.inference_path
    )

    return replace(
        settings,
        inference=store.load(),
    )
