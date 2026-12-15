
import sqlite3

import pytest

from contextlib import closing

from celeste.storage.database import Database
from celeste.storage.conversations import ConversationRepository
from celeste.storage.semantic import SemanticRepository


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()

    return db


@pytest.fixture
def repository(database):
    return SemanticRepository(database)


@pytest.fixture
def messages(database):
    conversations = ConversationRepository(database)
    conversation_id = conversations.create()

    return {
        "original": conversations.add_message(
            conversation_id,
            "user",
            "Nala pesa 16 kilos.",
        ),
        "update": conversations.add_message(
            conversation_id,
            "user",
            "Nala ahora pesa 18 kilos.",
        ),
        "correction": conversations.add_message(
            conversation_id,
            "user",
            "Me equivoqué, Nala pesa 17 kilos.",
        ),
        "independent": conversations.add_message(
            conversation_id,
            "user",
            "Vivo en Alicante.",
        ),
        "confirmation": conversations.add_message(
            conversation_id,
            "user",
            "Nala pesa exactamente 16 kilos.",
        ),
        "goal": conversations.add_message(
            conversation_id,
            "user",
            "Quiero comprar un Toyota Corolla.",
        ),
        "completed": conversations.add_message(
            conversation_id,
            "user",
            "He comprado un Toyota Corolla.",
        ),
        "assistant": conversations.add_message(
            conversation_id,
            "assistant",
            "Creo que Nala pesa 20 kilos.",
        ),
    }


# ==========================================================
# CREACION Y RECUPERACION
# ==========================================================

def test_add_knowledge(repository, messages):
    knowledge_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    knowledge = repository.get(knowledge_id)

    assert knowledge is not None
    assert knowledge["id"] == knowledge_id
    assert knowledge["content"] == "Nala pesa 16 kilos."
    assert knowledge["status"] == "ACTIVE"
    assert knowledge["supersedes_id"] is None
    assert knowledge["created_at"]


def test_get_nonexistent_knowledge(repository):
    assert repository.get(999) is None


def test_empty_repository(repository):
    assert repository.get_active() == []


def test_content_is_trimmed(repository, messages):
    knowledge_id = repository.add(
        "  Nala pesa 16 kilos.  ",
        [messages["original"]],
    )

    assert repository.get(knowledge_id)["content"] == (
        "Nala pesa 16 kilos."
    )


@pytest.mark.parametrize("content", ["", "   ", "\n\t"])
def test_empty_content_is_rejected(
    repository,
    messages,
    content,
):
    with pytest.raises(ValueError):
        repository.add(
            content,
            [messages["original"]],
        )

    assert repository.get_active() == []


# ==========================================================
# EVIDENCIAS
# ==========================================================

def test_knowledge_requires_evidence(repository):
    with pytest.raises(ValueError):
        repository.add(
            "Nala pesa 16 kilos.",
            [],
        )

    assert repository.get_active() == []


def test_nonexistent_evidence_is_rejected(repository):
    with pytest.raises(ValueError):
        repository.add(
            "Nala pesa 16 kilos.",
            [999],
        )

    assert repository.get_active() == []


def test_assistant_evidence_is_rejected(
    repository,
    messages,
):
    with pytest.raises(ValueError):
        repository.add(
            "Nala pesa 20 kilos.",
            [messages["assistant"]],
        )

    assert repository.get_active() == []


def test_get_evidence(repository, messages):
    knowledge_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    evidence = repository.get_evidence(knowledge_id)

    assert len(evidence) == 1
    assert evidence[0]["id"] == messages["original"]
    assert evidence[0]["role"] == "user"
    assert evidence[0]["content"] == "Nala pesa 16 kilos."


def test_get_evidence_for_nonexistent_knowledge(repository):
    assert repository.get_evidence(999) == []


def test_multiple_evidence_messages(repository, messages):
    knowledge_id = repository.add(
        "Nala pesa 16 kilos.",
        [
            messages["original"],
            messages["confirmation"],
        ],
    )

    evidence = repository.get_evidence(knowledge_id)

    assert [item["id"] for item in evidence] == [
        messages["original"],
        messages["confirmation"],
    ]


def test_duplicate_evidence_is_not_stored(
    repository,
    messages,
):
    knowledge_id = repository.add(
        "Nala pesa 16 kilos.",
        [
            messages["original"],
            messages["original"],
        ],
    )

    assert len(repository.get_evidence(knowledge_id)) == 1


def test_add_evidence(repository, messages):
    knowledge_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    repository.add_evidence(
        knowledge_id,
        [messages["confirmation"]],
    )

    assert len(repository.get_evidence(knowledge_id)) == 2


def test_add_existing_evidence_is_idempotent(
    repository,
    messages,
):
    knowledge_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    repository.add_evidence(
        knowledge_id,
        [messages["original"]],
    )

    assert len(repository.get_evidence(knowledge_id)) == 1


def test_add_evidence_to_nonexistent_knowledge(
    repository,
    messages,
):
    with pytest.raises(ValueError):
        repository.add_evidence(
            999,
            [messages["original"]],
        )


def test_invalid_additional_evidence_preserves_original(
    repository,
    messages,
):
    knowledge_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    with pytest.raises(ValueError):
        repository.add_evidence(
            knowledge_id,
            [
                messages["confirmation"],
                999,
            ],
        )

    evidence = repository.get_evidence(knowledge_id)

    assert len(evidence) == 1
    assert evidence[0]["id"] == messages["original"]


# ==========================================================
# REVISIONES
# ==========================================================

def test_update_preserves_previous_knowledge(
    repository,
    messages,
):
    previous_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    current_id = repository.revise(
        previous_id,
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
    )

    previous = repository.get(previous_id)
    current = repository.get(current_id)

    assert previous["status"] == "HISTORICAL"
    assert previous["content"] == "Nala pesa 16 kilos."

    assert current["status"] == "ACTIVE"
    assert current["content"] == "Nala pesa 18 kilos."
    assert current["supersedes_id"] == previous_id

    assert current_id != previous_id


def test_correction_invalidates_previous_knowledge(
    repository,
    messages,
):
    previous_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    current_id = repository.revise(
        previous_id,
        "Nala pesa 17 kilos.",
        [messages["correction"]],
        operation="CORRECT",
    )

    previous = repository.get(previous_id)
    current = repository.get(current_id)

    assert previous["status"] == "INVALIDATED"
    assert previous["content"] == "Nala pesa 16 kilos."

    assert current["status"] == "ACTIVE"
    assert current["content"] == "Nala pesa 17 kilos."
    assert current["supersedes_id"] == previous_id


def test_complete_preserves_previous_goal(
    repository,
    messages,
):
    goal_id = repository.add(
        "El usuario quiere comprar un Toyota Corolla.",
        [messages["goal"]],
    )

    result_id = repository.revise(
        goal_id,
        "El usuario ha comprado un Toyota Corolla.",
        [messages["completed"]],
        operation="COMPLETE",
    )

    goal = repository.get(goal_id)
    result = repository.get(result_id)

    assert goal["status"] == "COMPLETED"
    assert result["status"] == "ACTIVE"
    assert result["supersedes_id"] == goal_id


def test_revision_preserves_unaffected_knowledge(
    repository,
    messages,
):
    weight_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    residence_id = repository.add(
        "El usuario vive en Alicante.",
        [messages["independent"]],
    )

    original_residence = repository.get(residence_id)

    repository.revise(
        weight_id,
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
    )

    assert repository.get(residence_id) == original_residence


def test_revision_preserves_original_evidence(
    repository,
    messages,
):
    previous_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    current_id = repository.revise(
        previous_id,
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
    )

    previous_evidence = repository.get_evidence(previous_id)
    current_evidence = repository.get_evidence(current_id)

    assert [item["id"] for item in previous_evidence] == [
        messages["original"],
    ]

    assert [item["id"] for item in current_evidence] == [
        messages["update"],
    ]


def test_get_active_excludes_previous_versions(
    repository,
    messages,
):
    previous_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    current_id = repository.revise(
        previous_id,
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
    )

    active = repository.get_active()

    assert len(active) == 1
    assert active[0]["id"] == current_id


def test_multiple_successive_revisions(
    repository,
    messages,
):
    first_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    second_id = repository.revise(
        first_id,
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
    )

    third_id = repository.revise(
        second_id,
        "Nala pesa 17 kilos.",
        [messages["correction"]],
        operation="CORRECT",
    )

    first = repository.get(first_id)
    second = repository.get(second_id)
    third = repository.get(third_id)

    assert first["status"] == "HISTORICAL"

    assert second["status"] == "INVALIDATED"
    assert second["supersedes_id"] == first_id

    assert third["status"] == "ACTIVE"
    assert third["supersedes_id"] == second_id

    assert len(repository.get_active()) == 1


# ==========================================================
# PROTECCION FRENTE A OPERACIONES INVALIDAS
# ==========================================================

def test_invalid_revision_operation(repository, messages):
    knowledge_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    with pytest.raises(ValueError):
        repository.revise(
            knowledge_id,
            "Nala pesa 18 kilos.",
            [messages["update"]],
            operation="DELETE",
        )

    assert repository.get(knowledge_id)["status"] == "ACTIVE"


def test_revise_nonexistent_knowledge(repository, messages):
    with pytest.raises(ValueError):
        repository.revise(
            999,
            "Nala pesa 18 kilos.",
            [messages["update"]],
            operation="UPDATE",
        )


def test_revise_inactive_knowledge(repository, messages):
    previous_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    repository.revise(
        previous_id,
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
    )

    with pytest.raises(ValueError):
        repository.revise(
            previous_id,
            "Nala pesa 17 kilos.",
            [messages["correction"]],
            operation="CORRECT",
        )


def test_revision_requires_different_content(
    repository,
    messages,
):
    knowledge_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    with pytest.raises(ValueError):
        repository.revise(
            knowledge_id,
            "Nala pesa 16 kilos.",
            [messages["confirmation"]],
            operation="UPDATE",
        )

    assert len(repository.get_active()) == 1


def test_add_evidence_to_inactive_knowledge(
    repository,
    messages,
):
    previous_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    repository.revise(
        previous_id,
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
    )

    with pytest.raises(ValueError):
        repository.add_evidence(
            previous_id,
            [messages["confirmation"]],
        )


def test_revision_with_invalid_evidence_preserves_original(
    repository,
    messages,
):
    knowledge_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    original = repository.get(knowledge_id)

    with pytest.raises(ValueError):
        repository.revise(
            knowledge_id,
            "Nala pesa 18 kilos.",
            [999],
            operation="UPDATE",
        )

    assert repository.get(knowledge_id) == original
    assert len(repository.get_active()) == 1


# ==========================================================
# TRANSACCIONES
# ==========================================================

def test_add_rolls_back_if_evidence_insert_fails(
    database,
    repository,
    messages,
):
    with closing(database.connect()) as connection:
        connection.executescript("""
            CREATE TRIGGER reject_semantic_evidence
            BEFORE INSERT ON semantic_evidence
            BEGIN
                SELECT RAISE(ABORT, 'Forced evidence failure');
            END;
        """)

    with pytest.raises(sqlite3.IntegrityError):
        repository.add(
            "Nala pesa 16 kilos.",
            [messages["original"]],
        )

    with closing(database.connect()) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM semantic_knowledge"
        ).fetchone()[0]

    assert count == 0


def test_revision_rolls_back_if_evidence_insert_fails(
    database,
    repository,
    messages,
):
    knowledge_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    original = repository.get(knowledge_id)

    with closing(database.connect()) as connection:
        connection.executescript("""
            CREATE TRIGGER reject_semantic_evidence
            BEFORE INSERT ON semantic_evidence
            BEGIN
                SELECT RAISE(ABORT, 'Forced evidence failure');
            END;
        """)

    with pytest.raises(sqlite3.IntegrityError):
        repository.revise(
            knowledge_id,
            "Nala pesa 18 kilos.",
            [messages["update"]],
            operation="UPDATE",
        )

    assert repository.get(knowledge_id) == original

    with closing(database.connect()) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM semantic_knowledge"
        ).fetchone()[0]

    assert count == 1


# ==========================================================
# PERSISTENCIA
# ==========================================================

def test_semantic_repository_survives_reopening(
    database,
    repository,
    messages,
):
    previous_id = repository.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )

    current_id = repository.revise(
        previous_id,
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
    )

    reopened_database = Database(database.path)
    reopened_database.initialize()

    reopened = SemanticRepository(reopened_database)

    assert reopened.get(previous_id)["status"] == "HISTORICAL"
    assert reopened.get(current_id)["status"] == "ACTIVE"

    assert reopened.get(current_id)["supersedes_id"] == previous_id

    assert len(reopened.get_evidence(previous_id)) == 1
    assert len(reopened.get_evidence(current_id)) == 1
