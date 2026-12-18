import sqlite3

from uuid import uuid4

import pytest

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.evidence_repository import EvidenceRepository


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


def test_add_evidence(
    episodic,
    semantic,
    evidence,
):

    message_id = episodic.add_message(
        "user",
        "Kenya pesa 16 kilos."
    )

    observation_id = semantic.add_observation(
        "Kenya pesa 16 kilos."
    )

    inserted = evidence.add_evidence(
        observation_id,
        [message_id],
    )

    assert inserted == 1

    messages = evidence.get_messages(
        observation_id
    )

    assert len(messages) == 1
    assert messages[0]["id"] == message_id


def test_retrieves_initial_evidence(
    episodic,
    semantic,
    evidence,
):

    message_id = episodic.add_message(
        "user",
        "Mi perra se llama Kenya."
    )

    observation_id = semantic.add_observation(
        "La perra del usuario se llama Kenya.",
        evidence_message_ids=[message_id],
    )

    messages = evidence.get_messages(
        observation_id
    )

    assert [
        message["id"]
        for message in messages
    ] == [message_id]


def test_retrieves_messages_in_original_order(
    episodic,
    semantic,
    evidence,
):

    ids = [
        episodic.add_message(
            "user",
            "Hoy he llevado a Kenya al veterinario."
        ),
        episodic.add_message(
            "assistant",
            "Cuanto pesa ahora?"
        ),
        episodic.add_message(
            "user",
            "Pesa 16 kilos."
        ),
    ]

    observation_id = semantic.add_observation(
        "Kenya pesa 16 kilos."
    )

    evidence.add_evidence(
        observation_id,
        reversed(ids),
    )

    results = evidence.get_messages(
        observation_id
    )

    assert [
        message["id"]
        for message in results
    ] == ids

    assert [
        message["role"]
        for message in results
    ] == [
        "user",
        "assistant",
        "user",
    ]


def test_message_can_support_multiple_observations(
    episodic,
    semantic,
    evidence,
):

    message_id = episodic.add_message(
        "user",
        "Trabajo como programador en Alicante."
    )

    first = semantic.add_observation(
        "El usuario trabaja como programador.",
        evidence_message_ids=[message_id],
    )

    second = semantic.add_observation(
        "El usuario trabaja en Alicante.",
        evidence_message_ids=[message_id],
    )

    observations = evidence.get_observations(
        message_id
    )

    assert [
        observation["id"]
        for observation in observations
    ] == [
        first,
        second,
    ]


def test_add_evidence_is_idempotent(
    episodic,
    semantic,
    evidence,
):

    message_id = episodic.add_message(
        "user",
        "Kenya pesa 16 kilos."
    )

    observation_id = semantic.add_observation(
        "Kenya pesa 16 kilos."
    )

    assert evidence.add_evidence(
        observation_id,
        [message_id],
    ) == 1

    assert evidence.add_evidence(
        observation_id,
        [message_id],
    ) == 0

    assert len(
        evidence.get_messages(observation_id)
    ) == 1


def test_normalizes_duplicate_evidence(
    episodic,
    semantic,
    evidence,
):

    message_id = episodic.add_message(
        "user",
        "Kenya pesa 16 kilos."
    )

    observation_id = semantic.add_observation(
        "Kenya pesa 16 kilos."
    )

    assert evidence.add_evidence(
        observation_id,
        [message_id, message_id, message_id],
    ) == 1


def test_empty_evidence_is_noop(
    semantic,
    evidence,
):

    observation_id = semantic.add_observation(
        "Kenya pesa 16 kilos."
    )

    assert evidence.add_evidence(
        observation_id,
        [],
    ) == 0


def test_unknown_entities_return_empty_results(
    evidence,
):

    assert evidence.get_messages(999) == []

    assert evidence.get_observations(999) == []


def test_rejects_unknown_observation(
    episodic,
    evidence,
):

    message_id = episodic.add_message(
        "user",
        "Kenya pesa 16 kilos."
    )

    with pytest.raises(sqlite3.IntegrityError):

        evidence.add_evidence(
            999,
            [message_id],
        )


def test_rejects_unknown_message(
    semantic,
    evidence,
):

    observation_id = semantic.add_observation(
        "Kenya pesa 16 kilos."
    )

    with pytest.raises(sqlite3.IntegrityError):

        evidence.add_evidence(
            observation_id,
            [999],
        )

    assert evidence.get_messages(
        observation_id
    ) == []


def test_failed_batch_preserves_existing_evidence(
    episodic,
    semantic,
    evidence,
):

    first = episodic.add_message(
        "user",
        "Kenya pesa 16 kilos."
    )

    second = episodic.add_message(
        "user",
        "Kenya esta perfectamente."
    )

    observation_id = semantic.add_observation(
        "Kenya pesa 16 kilos.",
        evidence_message_ids=[first],
    )

    with pytest.raises(sqlite3.IntegrityError):

        evidence.add_evidence(
            observation_id,
            [second, 999999],
        )

    assert [
        message["id"]
        for message in evidence.get_messages(
            observation_id
        )
    ] == [first]


def test_evidence_is_isolated_between_users(
    database,
    episodic,
    semantic,
    evidence,
    tmp_path,
):

    other_database = MemoryDatabase(
        tmp_path / "pablo.db",
        str(uuid4()),
    )

    other_database.create()

    other_episodic = EpisodicRepository(
        other_database
    )

    other_semantic = SemanticRepository(
        other_database
    )

    other_evidence = EvidenceRepository(
        other_database
    )

    nico_message = episodic.add_message(
        "user",
        "Mi perra se llama Kenya."
    )

    pablo_message = other_episodic.add_message(
        "user",
        "Mi perro se llama Coco."
    )

    nico_observation = semantic.add_observation(
        "La perra de Nico se llama Kenya.",
        evidence_message_ids=[nico_message],
    )

    pablo_observation = other_semantic.add_observation(
        "El perro de Pablo se llama Coco.",
        evidence_message_ids=[pablo_message],
    )

    assert nico_message == pablo_message

    assert nico_observation == pablo_observation

    assert evidence.get_messages(
        nico_observation
    )[0]["content"] == (
        "Mi perra se llama Kenya."
    )

    assert other_evidence.get_messages(
        pablo_observation
    )[0]["content"] == (
        "Mi perro se llama Coco."
    )

    assert evidence.get_observations(
        nico_message
    )[0]["content"] == (
        "La perra de Nico se llama Kenya."
    )


def test_evidence_repository_rejects_wrong_owner(
    database,
):

    wrong_database = MemoryDatabase(
        database.path,
        str(uuid4()),
    )

    repository = EvidenceRepository(
        wrong_database
    )

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):

        repository.get_messages(1)