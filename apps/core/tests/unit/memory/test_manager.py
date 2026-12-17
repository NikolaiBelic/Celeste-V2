import shutil

import pytest

from uuid import uuid4
from contextlib import closing

from celeste.storage.central import CentralDatabase
from celeste.users import UserRepository
from celeste.memory.database import MemoryDatabase

from celeste.memory.manager import (
    MemoryManager,
    MemoryStoreStatus,
)


@pytest.fixture
def database(tmp_path):

    database = CentralDatabase(
        tmp_path / "central.db"
    )

    database.initialize()

    return database


@pytest.fixture
def users(database):
    return UserRepository(database)


@pytest.fixture
def manager(database, tmp_path):

    return MemoryManager(
        database,
        tmp_path / "memories",
    )


def test_initial_memory_status(users, manager):

    user = users.create("Nico")

    assert manager.get_status(user.id) == (
        MemoryStoreStatus.PROVISIONING
    )


def test_provision_memory(users, manager):

    user = users.create("Nico")

    memory = manager.provision(user.id)

    assert memory.path.is_file()
    assert memory.user_id == user.id

    assert manager.get_status(user.id) == (
        MemoryStoreStatus.READY
    )


def test_memory_path_uses_uuid(users, manager):

    user = users.create("Nico")

    memory = manager.provision(user.id)

    assert memory.path == (
        manager.memory_dir / f"{user.id}.db"
    )


def test_get_ready_memory(users, manager):

    user = users.create("Nico")

    created = manager.provision(user.id)
    recovered = manager.for_user(user.id)

    assert recovered.path == created.path
    assert recovered.user_id == created.user_id


def test_unknown_user_is_rejected(manager):

    with pytest.raises(LookupError):

        manager.for_user(str(uuid4()))


def test_unprovisioned_memory_is_not_accessible(
    users,
    manager,
):

    user = users.create("Nico")

    with pytest.raises(
        RuntimeError,
        match="Memory is not available",
    ):
        manager.for_user(user.id)

    assert not (
        manager.memory_dir / f"{user.id}.db"
    ).exists()


def test_independent_memory_files(users, manager):

    nico = users.create("Nico")
    pablo = users.create("Pablo")

    first = manager.provision(nico.id)
    second = manager.provision(pablo.id)

    assert first.path != second.path

    assert first.user_id == nico.id
    assert second.user_id == pablo.id


def test_repeated_provision_preserves_data(
    users,
    manager,
):

    user = users.create("Nico")

    memory = manager.provision(user.id)

    with closing(memory.connect()) as connection:

        connection.execute("""
            INSERT INTO episodic_messages (
                role,
                content,
                created_at
            )
            VALUES ('user', ?, ?)
        """, (
            "Mi perra se llama Kenya.",
            "2026-12-17T20:00:00+00:00",
        ))

        connection.commit()

    reopened = manager.provision(user.id)

    with closing(reopened.connect()) as connection:

        count = connection.execute("""
            SELECT COUNT(*)
            FROM episodic_messages
        """).fetchone()[0]

    assert count == 1


def test_missing_ready_memory_requires_recovery(
    users,
    manager,
):

    user = users.create("Nico")

    memory = manager.provision(user.id)

    memory.path.unlink()

    with pytest.raises(
        RuntimeError,
        match="Memory access failed",
    ):
        manager.for_user(user.id)

    assert manager.get_status(user.id) == (
        MemoryStoreStatus.RECOVERY_REQUIRED
    )

    assert not memory.path.exists()


def test_provision_does_not_recreate_missing_ready_memory(
    users,
    manager,
):

    user = users.create("Nico")

    memory = manager.provision(user.id)

    memory.path.unlink()

    with pytest.raises(
        RuntimeError,
        match="Memory provisioning failed",
    ):
        manager.provision(user.id)

    assert manager.get_status(user.id) == (
        MemoryStoreStatus.RECOVERY_REQUIRED
    )

    assert not memory.path.exists()


def test_wrong_owner_requires_recovery(
    users,
    manager,
):

    nico = users.create("Nico")
    pablo = users.create("Pablo")

    nico_memory = manager.provision(nico.id)
    pablo_memory = manager.provision(pablo.id)

    shutil.copyfile(
        pablo_memory.path,
        nico_memory.path,
    )

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):
        manager.for_user(nico.id)

    assert manager.get_status(nico.id) == (
        MemoryStoreStatus.RECOVERY_REQUIRED
    )

    assert manager.get_status(pablo.id) == (
        MemoryStoreStatus.READY
    )


def test_resume_interrupted_provisioning(
    users,
    manager,
):

    user = users.create("Nico")

    memory = MemoryDatabase(
        manager.memory_dir / f"{user.id}.db",
        user.id,
    )

    memory.create()

    assert manager.get_status(user.id) == (
        MemoryStoreStatus.PROVISIONING
    )

    recovered = manager.provision(user.id)

    assert recovered.path == memory.path

    assert manager.get_status(user.id) == (
        MemoryStoreStatus.READY
    )


def test_invalid_existing_memory_is_not_overwritten(
    users,
    manager,
):

    user = users.create("Nico")

    manager.memory_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = manager.memory_dir / f"{user.id}.db"

    original = b"Invalid database content"

    path.write_bytes(original)

    with pytest.raises(
        RuntimeError,
        match="Memory provisioning failed",
    ):
        manager.provision(user.id)

    assert path.read_bytes() == original

    assert manager.get_status(user.id) == (
        MemoryStoreStatus.RECOVERY_REQUIRED
    )


@pytest.mark.parametrize(
    "status",
    [
        "RECOVERY_REQUIRED",
        "DELETION_PENDING",
    ],
)
def test_block_unavailable_memory(
    database,
    users,
    manager,
    status,
):

    user = users.create("Nico")

    with closing(database.connect()) as connection:

        connection.execute("""
            UPDATE user_memory_stores
            SET status = ?
            WHERE users_id = ?
        """, (
            status,
            user.id,
        ))

        connection.commit()

    with pytest.raises(RuntimeError):
        manager.for_user(user.id)

    with pytest.raises(RuntimeError):
        manager.provision(user.id)


def test_invalid_uuid_is_rejected(manager):

    with pytest.raises(ValueError):

        manager.for_user("../nico")

def test_concurrent_memory_provisioning(
    users,
    manager,
):

    from threading import Barrier
    from concurrent.futures import ThreadPoolExecutor

    user = users.create("Nico")

    workers = 8

    barrier = Barrier(workers, timeout=10)

    def provision(_):

        barrier.wait()

        return manager.provision(user.id)

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        memories = list(
            executor.map(provision, range(workers))
        )

    paths = {
        memory.path
        for memory in memories
    }

    assert len(paths) == 1

    assert len(
        list(manager.memory_dir.glob("*.db"))
    ) == 1

    assert manager.get_status(user.id) == (
        MemoryStoreStatus.READY
    )

    for memory in memories:
        memory.validate()