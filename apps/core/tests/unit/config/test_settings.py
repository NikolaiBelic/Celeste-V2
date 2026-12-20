import pytest

from celeste.config import load_settings

@pytest.fixture(autouse=True)
def isolate_trace_configuration(monkeypatch):

    monkeypatch.setenv(
        "CELESTE_TRACE_ENABLED",
        "false",
    )

@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "celeste.config.settings.load_dotenv",
        lambda *args, **kwargs: None,
    )

    monkeypatch.delenv(
        "CELESTE_ENV",
        raising=False,
    )

    monkeypatch.setenv(
        "CELESTE_DATA_DIR",
        str(tmp_path),
    )


def test_default_environment_is_dev():
    settings = load_settings()

    assert settings.environment == "dev"
    assert settings.is_dev
    assert not settings.is_prod


def test_dev_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CELESTE_ENV", "dev")

    settings = load_settings()

    assert settings.data_dir == tmp_path / "dev"
    assert settings.database_path == (
        tmp_path / "dev" / "celeste_test.db"
    )
    assert settings.log_dir == tmp_path / "dev" / "logs"
    assert settings.backup_dir == tmp_path / "dev" / "backups"
    assert settings.log_level == "DEBUG"


def test_prod_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CELESTE_ENV", "prod")

    settings = load_settings()

    assert settings.is_prod
    assert not settings.is_dev
    assert settings.data_dir == tmp_path / "prod"
    assert settings.database_path == (
        tmp_path / "prod" / "celeste.db"
    )
    assert settings.log_dir == tmp_path / "prod" / "logs"
    assert settings.backup_dir == tmp_path / "prod" / "backups"
    assert settings.log_level == "INFO"


def test_invalid_environment(monkeypatch):
    monkeypatch.setenv("CELESTE_ENV", "unknown")

    with pytest.raises(
        ValueError,
        match="Invalid Celeste environment",
    ):
        load_settings()


def test_environment_normalization(monkeypatch):
    monkeypatch.setenv("CELESTE_ENV", " PROD ")

    settings = load_settings()

    assert settings.environment == "prod"


def test_environments_are_isolated(monkeypatch):
    monkeypatch.setenv("CELESTE_ENV", "dev")
    dev = load_settings()

    monkeypatch.setenv("CELESTE_ENV", "prod")
    prod = load_settings()

    assert dev.data_dir != prod.data_dir
    assert dev.database_path != prod.database_path
    assert dev.log_dir != prod.log_dir
    assert dev.backup_dir != prod.backup_dir

def test_database_environment_isolation(monkeypatch, tmp_path):

    from celeste.storage.central import CentralDatabase
    from celeste.users.repository import UserRepository
    from celeste.users.service import UserService
    from celeste.memory.manager import MemoryManager
    from celeste.memory.episodic.repository import EpisodicRepository

    monkeypatch.setenv("CELESTE_ENV", "dev")
    dev_settings = load_settings()

    monkeypatch.setenv("CELESTE_ENV", "prod")
    prod_settings = load_settings()

    dev_db = CentralDatabase(dev_settings.database_path)
    prod_db = CentralDatabase(prod_settings.database_path)

    dev_db.initialize()
    prod_db.initialize()

    dev_users = UserRepository(dev_db)
    prod_users = UserRepository(prod_db)

    dev_manager = MemoryManager(
        dev_db,
        dev_settings.memory_dir,
    )

    prod_manager = MemoryManager(
        prod_db,
        prod_settings.memory_dir,
    )

    dev_service = UserService(
        dev_users,
        dev_manager,
    )

    prod_service = UserService(
        prod_users,
        prod_manager,
    )

    dev_user = dev_service.register_initial_admin("Nico")

    assert dev_users.count() == 1
    assert prod_users.count() == 0

    prod_user = prod_service.register_initial_admin("Nico")

    dev_memory = dev_manager.for_user(dev_user.id)
    prod_memory = prod_manager.for_user(prod_user.id)

    dev_repository = EpisodicRepository(dev_memory)
    prod_repository = EpisodicRepository(prod_memory)

    dev_repository.add_message(
        "user",
        "Mensaje exclusivo de DEV",
    )

    assert len(dev_repository.get_messages()) == 1
    assert prod_repository.get_messages() == []

    assert dev_memory.path != prod_memory.path
    assert dev_user.id != prod_user.id


def test_dev_memory_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("CELESTE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CELESTE_ENV", "dev")

    settings = load_settings()

    assert settings.memory_dir == (
        tmp_path.resolve() / "dev" / "memories"
    )


def test_prod_memory_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("CELESTE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CELESTE_ENV", "prod")

    settings = load_settings()

    assert settings.memory_dir == (
        tmp_path.resolve() / "prod" / "memories"
    )


def test_memory_directory_environment_isolation(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("CELESTE_DATA_DIR", str(tmp_path))

    monkeypatch.setenv("CELESTE_ENV", "dev")
    dev_settings = load_settings()

    monkeypatch.setenv("CELESTE_ENV", "prod")
    prod_settings = load_settings()

    assert dev_settings.memory_dir != prod_settings.memory_dir