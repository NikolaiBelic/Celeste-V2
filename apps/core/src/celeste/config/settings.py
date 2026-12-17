import os

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv


Environment = Literal["dev", "prod"]

CORE_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True)
class Settings:

    environment: Environment
    data_dir: Path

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
    def memory_dir(self) -> Path:
        return self.data_dir / "memories"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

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

    return Settings(
        environment=environment,
        data_dir=data_root / environment,
    )