import sqlite3

from contextlib import closing
from datetime import datetime, timedelta
from uuid import uuid4

import pytest

from celeste.memory.database import MemoryDatabase
from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.episodic.repository import EpisodicRepository


@pytest.fixture
def database(tmp_path):

    database = MemoryDatabase(
        tmp_path / "memory.db",
        str(uuid4()),
    )

    database.create()

    return database


@pytest.fixture
def repository(database):

    return SemanticRepository(database)


@pytest.fixture
def episodic(database):

    return EpisodicRepository(database)


def test_add_observation(repository):

    observation_id = repository.add_observation(
        "Kenya pesa 16 kilos."
    )

    observation = repository.get_observation(
        observation_id
    )

    assert observation["id"] == observation_id

    assert observation["content"] == (
        "Kenya pesa 16 kilos."
    )

    assert repository.count() == 1


def test_observation_timestamp_is_utc(repository):

    observation_id = repository.add_observation(
        "El usuario trabaja como programador."
    )

    observation = repository.get_observation(
        observation_id
    )

    created_at = datetime.fromisoformat(
        observation["created_at"]
    )

    assert created_at.utcoffset() == timedelta(0)


def test_normalizes_observation_content(repository):

    observation_id = repository.add_observation(
        "  Kenya pesa 16 kilos.  "
    )

    assert repository.get_observation(
        observation_id
    )["content"] == "Kenya pesa 16 kilos."


@pytest.mark.parametrize(
    "content",
    ["", " ", "\t", "\n"],
)
def test_rejects_empty_observation(
    repository,
    content,
):

    with pytest.raises(
        ValueError,
        match="Observation content cannot be empty",
    ):

        repository.add_observation(content)

    assert repository.count() == 0


def test_unknown_observation_returns_none(repository):

    assert repository.get_observation(999) is None


def test_empty_repository(repository):

    assert repository.get_observations() == []
    assert repository.get_recent_observations() == []
    assert repository.count() == 0


def test_preserves_contradictory_observations(repository):

    first = repository.add_observation(
        "Kenya pesa 16 kilos."
    )

    second = repository.add_observation(
        "Kenya pesa 14 kilos."
    )

    assert first != second

    observations = repository.get_observations()

    assert [
        observation["content"]
        for observation in observations
    ] == [
        "Kenya pesa 16 kilos.",
        "Kenya pesa 14 kilos.",
    ]


def test_allows_repeated_observations(repository):

    first = repository.add_observation(
        "Al usuario le gusta leer."
    )

    second = repository.add_observation(
        "Al usuario le gusta leer."
    )

    assert first != second
    assert repository.count() == 2


def test_recent_observations_preserve_order(repository):

    ids = [
        repository.add_observation(
            f"Observacion {index}"
        )
        for index in range(5)
    ]

    results = repository.get_recent_observations(
        limit=2
    )

    assert [
        observation["id"]
        for observation in results
    ] == ids[-2:]


@pytest.mark.parametrize("limit", [0, -1])
def test_rejects_invalid_limit(repository, limit):

    with pytest.raises(
        ValueError,
        match="Observation limit must be positive",
    ):

        repository.get_recent_observations(
            limit=limit
        )


def test_observation_persists_between_instances(
    database,
    repository,
):

    observation_id = repository.add_observation(
        "Kenya pesa 16 kilos."
    )

    reopened = SemanticRepository(
        MemoryDatabase(
            database.path,
            database.user_id,
        )
    )

    assert reopened.get_observation(
        observation_id
    ) == repository.get_observation(
        observation_id
    )


def test_observation_with_multiple_evidences(
    database,
    repository,
    episodic,
):

    first = episodic.add_message(
        "user",
        "Hoy he llevado a Kenya al veterinario."
    )

    second = episodic.add_message(
        "assistant",
        "Cuanto pesa ahora?"
    )

    third = episodic.add_message(
        "user",
        "Pesa 16 kilos."
    )

    observation_id = repository.add_observation(
        "Kenya pesa 16 kilos.",
        evidence_message_ids=[
            first,
            second,
            third,
        ],
    )

    with closing(database.connect()) as connection:

        evidence = connection.execute(
            """
            SELECT episodic_messages_id
            FROM semantic_evidence
            WHERE semantic_observations_id = ?
            ORDER BY episodic_messages_id
            """,
            (observation_id,),
        ).fetchall()

    assert [
        row["episodic_messages_id"]
        for row in evidence
    ] == [
        first,
        second,
        third,
    ]


def test_duplicate_evidence_ids_are_normalized(
    database,
    repository,
    episodic,
):

    message_id = episodic.add_message(
        "user",
        "Kenya pesa 16 kilos."
    )

    observation_id = repository.add_observation(
        "Kenya pesa 16 kilos.",
        evidence_message_ids=[
            message_id,
            message_id,
            message_id,
        ],
    )

    with closing(database.connect()) as connection:

        count = connection.execute(
            """
            SELECT COUNT(*)
            FROM semantic_evidence
            WHERE semantic_observations_id = ?
            """,
            (observation_id,),
        ).fetchone()[0]

    assert count == 1


def test_invalid_evidence_rolls_back_observation(
    database,
    repository,
    episodic,
):

    valid_message = episodic.add_message(
        "user",
        "Kenya pesa 16 kilos."
    )

    with pytest.raises(sqlite3.IntegrityError):

        repository.add_observation(
            "Kenya pesa 16 kilos.",
            evidence_message_ids=[
                valid_message,
                999999,
            ],
        )

    assert repository.count() == 0

    with closing(database.connect()) as connection:

        evidence_count = connection.execute(
            "SELECT COUNT(*) FROM semantic_evidence"
        ).fetchone()[0]

        fts_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM semantic_observations_fts
            WHERE semantic_observations_fts MATCH ?
            """,
            ("Kenya",),
        ).fetchone()[0]

    assert evidence_count == 0
    assert fts_count == 0


def test_observation_is_automatically_indexed(
    database,
    repository,
):

    observation_id = repository.add_observation(
        "Kenya pesa 16 kilos."
    )

    with closing(database.connect()) as connection:

        results = connection.execute(
            """
            SELECT rowid, content
            FROM semantic_observations_fts
            WHERE semantic_observations_fts MATCH ?
            """,
            ("Kenya",),
        ).fetchall()

    assert len(results) == 1
    assert results[0]["rowid"] == observation_id


def test_semantic_memory_is_isolated(
    database,
    repository,
    tmp_path,
):

    other_database = MemoryDatabase(
        tmp_path / "other.db",
        str(uuid4()),
    )

    other_database.create()

    other_repository = SemanticRepository(
        other_database
    )

    nico_observation = repository.add_observation(
        "Kenya pesa 16 kilos."
    )

    pablo_observation = other_repository.add_observation(
        "Coco pesa 10 kilos."
    )

    assert nico_observation == pablo_observation

    assert repository.get_observation(
        nico_observation
    )["content"] == "Kenya pesa 16 kilos."

    assert other_repository.get_observation(
        pablo_observation
    )["content"] == "Coco pesa 10 kilos."

    assert repository.count() == 1
    assert other_repository.count() == 1


def test_semantic_repository_rejects_wrong_owner(
    database,
):

    wrong_database = MemoryDatabase(
        database.path,
        str(uuid4()),
    )

    repository = SemanticRepository(
        wrong_database
    )

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):

        repository.add_observation(
            "Recuerdo no autorizado."
        )