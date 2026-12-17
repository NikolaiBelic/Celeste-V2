
import pytest

from uuid import UUID, uuid4

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from celeste.storage.central import CentralDatabase
from celeste.users import (
    User,
    UserRepository,
    UserService,
    UserSetupState,
)

from celeste.memory.manager import (
    MemoryManager,
    MemoryStoreStatus,
)


@pytest.fixture
def database(tmp_path):
    db = CentralDatabase(tmp_path / "users_test.db")
    db.initialize()
    return db


@pytest.fixture
def repository(database):
    return UserRepository(database)

@pytest.fixture
def memory_manager(database, tmp_path):

    return MemoryManager(
        database,
        tmp_path / "memories",
    )

@pytest.fixture
def service(repository, memory_manager):

    return UserService(
        repository,
        memory_manager,
    )

def test_empty_installation_requires_initial_setup(service):
    assert (
        service.get_setup_state()
        == UserSetupState.INITIAL_SETUP_REQUIRED
    )


def test_register_initial_admin(service, repository):
    user = service.register_initial_admin("Nico")

    assert isinstance(user, User)
    assert user.display_name == "Nico"
    assert user.is_admin is True
    assert repository.count() == 1
    assert repository.get(user.id) == user


def test_registration_normalizes_display_name(service):
    user = service.register_initial_admin("  Nico  ")

    assert user.display_name == "Nico"


@pytest.mark.parametrize(
    "display_name",
    ["", " ", "   ", "\t", "\n"],
)
def test_registration_rejects_empty_name(
    service,
    repository,
    display_name,
):
    with pytest.raises(
        ValueError,
        match="Display name cannot be empty",
    ):
        service.register_initial_admin(display_name)

    assert repository.count() == 0


def test_installation_ready_after_registration(service):
    service.register_initial_admin("Nico")

    assert (
        service.get_setup_state()
        == UserSetupState.READY
    )


def test_second_initial_registration_is_rejected(
    service,
    repository,
):
    first = service.register_initial_admin("Nico")

    with pytest.raises(
        RuntimeError,
        match="Initial administrator setup is no longer available",
    ):
        service.register_initial_admin("Pablo")

    assert repository.get_all() == [first]


def test_installation_without_admin_requires_recovery(
    service,
    repository,
):
    repository.create("Pablo")

    assert (
        service.get_setup_state()
        == UserSetupState.ADMIN_RECOVERY_REQUIRED
    )


def test_recovery_state_prevents_initial_registration(
    service,
    repository,
):
    existing = repository.create("Pablo")

    with pytest.raises(
        RuntimeError,
        match="Initial administrator setup is no longer available",
    ):
        service.register_initial_admin("Nico")

    assert repository.get_all() == [existing]
    assert repository.get(existing.id).is_admin is False


def test_installation_with_multiple_users_is_ready(
    service,
    repository,
):
    service.register_initial_admin("Nico")

    repository.create("Pablo")
    repository.create("Laura")

    assert (
        service.get_setup_state()
        == UserSetupState.READY
    )


def test_installation_with_multiple_admins_is_ready(
    service,
    repository,
):
    service.register_initial_admin("Nico")

    repository.create("Pablo", is_admin=True)

    assert (
        service.get_setup_state()
        == UserSetupState.READY
    )


def test_get_existing_user(service):
    created = service.register_initial_admin("Nico")

    assert service.get_user(created.id) == created


def test_get_unknown_user(service):
    assert service.get_user(str(uuid4())) is None


def test_setup_state_persists_between_instances(
    database,
    service,
):
    service.register_initial_admin("Nico")

    reopened_database = CentralDatabase(
        database.path
    )

    new_service = UserService(
        UserRepository(reopened_database),
        MemoryManager(
            reopened_database,
            service.memory_manager.memory_dir,
        ),
    )

    assert (
        new_service.get_setup_state()
        == UserSetupState.READY
    )


def test_concurrent_initial_admin_registration(database):
    workers = 8

    barrier = Barrier(workers, timeout=10)

    def register(index):
        repository = UserRepository(
            CentralDatabase(database.path)
        )

        service = UserService(
            repository,
            MemoryManager(
                repository.database,
                database.path.parent / "memories",
            ),
        )

        barrier.wait()

        try:
            return service.register_initial_admin(
                f"User {index}"
            )

        except RuntimeError as error:
            assert (
                str(error)
                == "Initial administrator setup "
                   "is no longer available"
            )

            return None

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        results = list(
            executor.map(register, range(workers))
        )

    successful = [
        result
        for result in results
        if result is not None
    ]

    assert len(successful) == 1

    repository = UserRepository(database)

    assert repository.count() == 1
    assert repository.get_all() == successful
    assert successful[0].is_admin is True

    assert (
        repository.get_setup_state()
        == UserSetupState.READY
    )

def test_initial_admin_memory_is_ready(
    service,
    memory_manager,
):

    user = service.register_initial_admin("Nico")

    assert memory_manager.get_status(user.id) == (
        MemoryStoreStatus.READY
    )

    memory = memory_manager.for_user(user.id)

    assert memory.path.is_file()


def test_register_regular_user(
    service,
    repository,
    memory_manager,
):

    service.register_initial_admin("Nico")

    user = service.register_user("  Pablo  ")

    assert user.display_name == "Pablo"
    assert user.is_admin is False
    assert repository.count() == 2

    assert memory_manager.get_status(user.id) == (
        MemoryStoreStatus.READY
    )


def test_registered_users_have_independent_memories(
    service,
    memory_manager,
):

    nico = service.register_initial_admin("Nico")
    pablo = service.register_user("Pablo")

    nico_memory = memory_manager.for_user(nico.id)
    pablo_memory = memory_manager.for_user(pablo.id)

    assert nico_memory.path != pablo_memory.path

    assert nico_memory.user_id == nico.id
    assert pablo_memory.user_id == pablo.id


def test_registration_failure_preserves_pending_identity(
    service,
    repository,
    memory_manager,
    monkeypatch,
):

    def fail_provisioning(user_id):
        raise RuntimeError(
            "Simulated interruption"
        )

    monkeypatch.setattr(
        memory_manager,
        "provision",
        fail_provisioning,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated interruption",
    ):
        service.register_initial_admin("Nico")

    assert repository.count() == 1

    user = repository.get_all()[0]

    assert user.is_admin is True

    assert memory_manager.get_status(user.id) == (
        MemoryStoreStatus.PROVISIONING
    )