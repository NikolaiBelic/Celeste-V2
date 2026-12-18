import sqlite3

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from uuid import uuid4

import pytest

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.evidence_repository import EvidenceRepository
from celeste.memory.semantic.learning_repository import LearningRepository


@pytest.fixture
def database(tmp_path):

    database = MemoryDatabase(
        tmp_path / "memory.db",
        str(uuid4()),
    )

    database.create()

    return database


@pytest.fixture
def episodic(database):

    return EpisodicRepository(database)


@pytest.fixture
def semantic(database):

    return SemanticRepository(database)


@pytest.fixture
def evidence(database):

    return EvidenceRepository(database)


@pytest.fixture
def learning(database):

    return LearningRepository(database)


def test_unknown_learning_result(learning):

    assert learning.get_result(999) is None


def test_records_learned_observation(
    episodic,
    semantic,
    evidence,
    learning,
):

    message_id = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    result = learning.record_result(
        message_id,
        "La perra del usuario se llama Kenya.",
    )

    assert result["outcome"] == "LEARNED"

    observation_id = result[
        "semantic_observations_id"
    ]

    assert observation_id is not None

    assert semantic.get_observation(
        observation_id
    )["content"] == (
        "La perra del usuario se llama Kenya."
    )

    assert evidence.get_messages(
        observation_id
    )[0]["id"] == message_id

    assert learning.get_result(
        message_id
    ) == result


def test_records_skipped_message(
    episodic,
    semantic,
    learning,
):

    message_id = episodic.add_message(
        "user",
        "Gracias.",
    )

    result = learning.record_result(
        message_id,
        None,
    )

    assert result["outcome"] == "SKIPPED"

    assert result["semantic_observations_id"] is None

    assert semantic.count() == 0

    assert learning.get_result(
        message_id
    ) == result


def test_learning_result_is_idempotent(
    episodic,
    semantic,
    learning,
):

    message_id = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    first = learning.record_result(
        message_id,
        "La perra del usuario se llama Kenya.",
    )

    second = learning.record_result(
        message_id,
        "La perra del usuario se llama Coco.",
    )

    assert first == second

    assert semantic.count() == 1

    assert semantic.get_observation(
        first["semantic_observations_id"]
    )["content"] == (
        "La perra del usuario se llama Kenya."
    )


def test_skipped_result_is_idempotent(
    episodic,
    semantic,
    learning,
):

    message_id = episodic.add_message(
        "user",
        "Gracias.",
    )

    first = learning.record_result(
        message_id,
        None,
    )

    second = learning.record_result(
        message_id,
        "Observacion nueva.",
    )

    assert first == second

    assert semantic.count() == 0


def test_rejects_assistant_source(
    episodic,
    semantic,
    learning,
):

    message_id = episodic.add_message(
        "assistant",
        "Kenya pesa 16 kilos.",
    )

    with pytest.raises(
        ValueError,
        match="Learning requires a user message",
    ):

        learning.record_result(
            message_id,
            "Kenya pesa 16 kilos.",
        )

    assert semantic.count() == 0


def test_rejects_unknown_source(
    learning,
):

    with pytest.raises(
        ValueError,
        match="Source message not found",
    ):

        learning.record_result(
            999,
            "Observacion nueva.",
        )


def test_rejects_blank_observation(
    episodic,
    learning,
):

    message_id = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    with pytest.raises(
        ValueError,
        match="Observation content cannot be empty",
    ):

        learning.record_result(
            message_id,
            "   ",
        )

    assert learning.get_result(
        message_id
    ) is None


def test_failed_learning_rolls_back_everything(
    database,
    episodic,
    semantic,
    learning,
):

    message_id = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    with closing(database.connect()) as connection:

        connection.execute("""
            CREATE TRIGGER reject_learning_result
            BEFORE INSERT ON semantic_learning_results
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'Simulated learning failure'
                );
            END;
        """)

        connection.commit()

    with pytest.raises(
        sqlite3.IntegrityError,
        match="Simulated learning failure",
    ):

        learning.record_result(
            message_id,
            "La perra se llama Kenya.",
        )

    assert semantic.count() == 0

    assert learning.get_result(
        message_id
    ) is None

    with closing(database.connect()) as connection:

        evidence_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM semantic_evidence
            """
        ).fetchone()[0]

        fts_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM semantic_observations_fts
            WHERE semantic_observations_fts MATCH 'Kenya'
            """
        ).fetchone()[0]

    assert evidence_count == 0

    assert fts_count == 0


def test_learning_is_isolated_between_users(
    database,
    episodic,
    learning,
    tmp_path,
):

    other_database = MemoryDatabase(
        tmp_path / "other.db",
        str(uuid4()),
    )

    other_database.create()

    other_episodic = EpisodicRepository(
        other_database
    )

    other_learning = LearningRepository(
        other_database
    )

    nico_message = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    pablo_message = other_episodic.add_message(
        "user",
        "Mi perro se llama Coco.",
    )

    assert nico_message == pablo_message

    learning.record_result(
        nico_message,
        "La perra se llama Kenya.",
    )

    assert other_learning.get_result(
        pablo_message
    ) is None

    other_learning.record_result(
        pablo_message,
        None,
    )

    assert learning.get_result(
        nico_message
    )["outcome"] == "LEARNED"

    assert other_learning.get_result(
        pablo_message
    )["outcome"] == "SKIPPED"


def test_deleted_observation_does_not_trigger_relearning(
    database,
    episodic,
    semantic,
    learning,
):

    message_id = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    result = learning.record_result(
        message_id,
        "La perra se llama Kenya.",
    )

    with closing(database.connect()) as connection:

        connection.execute(
            """
            DELETE FROM semantic_observations
            WHERE id = ?
            """,
            (
                result["semantic_observations_id"],
            ),
        )

        connection.commit()

    repeated = learning.record_result(
        message_id,
        "La perra se llama Kenya.",
    )

    assert repeated["outcome"] == "LEARNED"

    assert repeated[
        "semantic_observations_id"
    ] is None

    assert semantic.count() == 0


def test_concurrent_learning_is_idempotent(
    database,
    episodic,
    semantic,
):

    message_id = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    barrier = Barrier(2, timeout=10)

    def record():

        repository = LearningRepository(
            database
        )

        barrier.wait()

        return repository.record_result(
            message_id,
            "La perra se llama Kenya.",
        )

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:

        futures = [
            executor.submit(record)
            for _ in range(2)
        ]

        results = [
            future.result()
            for future in futures
        ]

    assert results[0] == results[1]

    assert semantic.count() == 1