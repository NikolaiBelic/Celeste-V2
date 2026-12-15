
import sqlite3

import pytest

from contextlib import closing

from celeste.storage.database import Database
from celeste.storage.conversations import ConversationRepository
from celeste.storage.semantic import SemanticRepository
from celeste.storage.proposals import ProposalRepository


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "test.db")
    db.initialize()

    return db


@pytest.fixture
def semantic(database):
    return SemanticRepository(database)


@pytest.fixture
def proposals(database):
    return ProposalRepository(database)


@pytest.fixture
def messages(database):
    repository = ConversationRepository(database)
    conversation_id = repository.create()

    contents = {
        "original": "Nala pesa 16 kilos.",
        "update": "Nala ahora pesa 18 kilos.",
        "correction": "Me equivoqué, Nala pesa 17 kilos.",
        "confirmation": "Nala pesa exactamente 16 kilos.",
        "independent": "Vivo en Alicante.",
        "goal": "Quiero comprar un Toyota Corolla.",
        "completed": "He comprado un Toyota Corolla.",
    }

    result = {
        key: repository.add_message(
            conversation_id,
            "user",
            content,
        )
        for key, content in contents.items()
    }

    result["assistant"] = repository.add_message(
        conversation_id,
        "assistant",
        "Creo que Nala pesa 20 kilos.",
    )

    return result


@pytest.fixture
def knowledge(semantic, messages):
    return semantic.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
    )


# ==========================================================
# CREATION AND RETRIEVAL
# ==========================================================

def test_add_pending_proposal(proposals, messages):
    proposal_id = proposals.add(
        "El usuario vive en Alicante.",
        [messages["independent"]],
        operation="ADD",
    )

    proposal = proposals.get(proposal_id)

    assert proposal["id"] == proposal_id
    assert proposal["operation"] == "ADD"
    assert proposal["status"] == "PENDING"
    assert proposal["target_id"] is None
    assert proposal["resolved_at"] is None
    assert proposal["resolution_reason"] is None
    assert proposal["created_at"]


def test_get_nonexistent_proposal(proposals):
    assert proposals.get(999) is None


def test_empty_pending_proposals(proposals):
    assert proposals.get_pending() == []


def test_proposal_does_not_modify_knowledge(
    proposals,
    semantic,
    knowledge,
    messages,
):
    original = semantic.get(knowledge)

    proposals.add(
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
        target_id=knowledge,
    )

    assert semantic.get(knowledge) == original
    assert len(semantic.get_active()) == 1


def test_pending_add_does_not_create_knowledge(
    proposals,
    semantic,
    messages,
):
    proposals.add(
        "El usuario vive en Alicante.",
        [messages["independent"]],
        operation="ADD",
    )

    assert semantic.get_active() == []


def test_multiple_pending_proposals(proposals, messages):
    first_id = proposals.add(
        "El usuario vive en Alicante.",
        [messages["independent"]],
        operation="ADD",
    )

    second_id = proposals.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
        operation="ADD",
    )

    assert [
        item["id"]
        for item in proposals.get_pending()
    ] == [first_id, second_id]


def test_proposal_content_is_trimmed(proposals, messages):
    proposal_id = proposals.add(
        "  Nala pesa 16 kilos.  ",
        [messages["original"]],
        operation="ADD",
    )

    assert proposals.get(proposal_id)["content"] == (
        "Nala pesa 16 kilos."
    )


# ==========================================================
# VALIDATION
# ==========================================================

@pytest.mark.parametrize("content", ["", " ", "\n\t"])
def test_empty_content_is_rejected(
    proposals,
    messages,
    content,
):
    with pytest.raises(ValueError):
        proposals.add(
            content,
            [messages["original"]],
            operation="ADD",
        )

    assert proposals.get_pending() == []


def test_invalid_operation_is_rejected(proposals, messages):
    with pytest.raises(ValueError):
        proposals.add(
            "Nala pesa 16 kilos.",
            [messages["original"]],
            operation="DELETE",
        )


def test_add_cannot_have_target(
    proposals,
    knowledge,
    messages,
):
    with pytest.raises(ValueError):
        proposals.add(
            "Nala pesa 16 kilos.",
            [messages["original"]],
            operation="ADD",
            target_id=knowledge,
        )


@pytest.mark.parametrize(
    "operation",
    ["UPDATE", "CORRECT", "COMPLETE", "DUPLICATE"],
)
def test_operation_requires_target(
    proposals,
    messages,
    operation,
):
    with pytest.raises(ValueError):
        proposals.add(
            "Nala pesa 18 kilos.",
            [messages["update"]],
            operation=operation,
        )


def test_nonexistent_target_is_rejected(proposals, messages):
    with pytest.raises(ValueError):
        proposals.add(
            "Nala pesa 18 kilos.",
            [messages["update"]],
            operation="UPDATE",
            target_id=999,
        )


def test_inactive_target_is_rejected(
    proposals,
    semantic,
    knowledge,
    messages,
):
    semantic.revise(
        knowledge,
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
    )

    with pytest.raises(ValueError):
        proposals.add(
            "Nala pesa 17 kilos.",
            [messages["correction"]],
            operation="CORRECT",
            target_id=knowledge,
        )


def test_proposal_requires_evidence(proposals):
    with pytest.raises(ValueError):
        proposals.add(
            "Nala pesa 16 kilos.",
            [],
            operation="ADD",
        )


def test_nonexistent_evidence_is_rejected(proposals):
    with pytest.raises(ValueError):
        proposals.add(
            "Nala pesa 16 kilos.",
            [999],
            operation="ADD",
        )


def test_assistant_evidence_is_rejected(proposals, messages):
    with pytest.raises(ValueError):
        proposals.add(
            "Nala pesa 20 kilos.",
            [messages["assistant"]],
            operation="ADD",
        )


# ==========================================================
# EVIDENCE
# ==========================================================

def test_get_proposal_evidence(proposals, messages):
    proposal_id = proposals.add(
        "Nala pesa 16 kilos.",
        [
            messages["original"],
            messages["confirmation"],
        ],
        operation="ADD",
    )

    evidence = proposals.get_evidence(proposal_id)

    assert [item["id"] for item in evidence] == [
        messages["original"],
        messages["confirmation"],
    ]

    assert all(
        item["role"] == "user"
        for item in evidence
    )


def test_duplicate_evidence_is_not_stored(proposals, messages):
    proposal_id = proposals.add(
        "Nala pesa 16 kilos.",
        [
            messages["original"],
            messages["original"],
        ],
        operation="ADD",
    )

    assert len(proposals.get_evidence(proposal_id)) == 1


def test_nonexistent_proposal_has_no_evidence(proposals):
    assert proposals.get_evidence(999) == []


# ==========================================================
# APPLICATION
# ==========================================================

def test_apply_add_proposal(
    proposals,
    semantic,
    messages,
):
    proposal_id = proposals.add(
        "El usuario vive en Alicante.",
        [messages["independent"]],
        operation="ADD",
    )

    knowledge_id = proposals.apply(
        proposal_id,
        reason="Explicit user statement",
    )

    knowledge = semantic.get(knowledge_id)
    proposal = proposals.get(proposal_id)

    assert knowledge["content"] == (
        "El usuario vive en Alicante."
    )

    assert knowledge["status"] == "ACTIVE"
    assert proposal["status"] == "APPLIED"
    assert proposal["resolved_at"]

    assert proposal["resolution_reason"] == (
        "Explicit user statement"
    )

    evidence = semantic.get_evidence(knowledge_id)

    assert evidence[0]["id"] == messages["independent"]

    assert proposals.get_pending() == []


@pytest.mark.parametrize(
    "operation,expected_status,message_key,content",
    [
        (
            "UPDATE",
            "HISTORICAL",
            "update",
            "Nala pesa 18 kilos.",
        ),
        (
            "CORRECT",
            "INVALIDATED",
            "correction",
            "Nala pesa 17 kilos.",
        ),
    ],
)
def test_apply_revision_proposal(
    proposals,
    semantic,
    knowledge,
    messages,
    operation,
    expected_status,
    message_key,
    content,
):
    proposal_id = proposals.add(
        content,
        [messages[message_key]],
        operation=operation,
        target_id=knowledge,
    )

    new_id = proposals.apply(
        proposal_id,
        reason="Verified change",
    )

    previous = semantic.get(knowledge)
    current = semantic.get(new_id)

    assert previous["status"] == expected_status
    assert previous["content"] == "Nala pesa 16 kilos."

    assert current["status"] == "ACTIVE"
    assert current["content"] == content
    assert current["supersedes_id"] == knowledge

    assert proposals.get(proposal_id)["status"] == "APPLIED"


def test_apply_complete_proposal(
    proposals,
    semantic,
    messages,
):
    goal_id = semantic.add(
        "El usuario quiere comprar un Toyota Corolla.",
        [messages["goal"]],
    )

    proposal_id = proposals.add(
        "El usuario ha comprado un Toyota Corolla.",
        [messages["completed"]],
        operation="COMPLETE",
        target_id=goal_id,
    )

    new_id = proposals.apply(
        proposal_id,
        reason="Goal completed",
    )

    assert semantic.get(goal_id)["status"] == "COMPLETED"
    assert semantic.get(new_id)["status"] == "ACTIVE"

    assert semantic.get(new_id)["supersedes_id"] == goal_id

    assert proposals.get(proposal_id)["status"] == "APPLIED"


def test_apply_duplicate_adds_evidence(
    proposals,
    semantic,
    knowledge,
    messages,
):
    original = semantic.get(knowledge)

    proposal_id = proposals.add(
        "Nala pesa exactamente 16 kilos.",
        [messages["confirmation"]],
        operation="DUPLICATE",
        target_id=knowledge,
    )

    result_id = proposals.apply(
        proposal_id,
        reason="Equivalent knowledge",
    )

    assert result_id == knowledge
    assert semantic.get(knowledge) == original

    evidence = semantic.get_evidence(knowledge)

    assert [item["id"] for item in evidence] == [
        messages["original"],
        messages["confirmation"],
    ]

    assert len(semantic.get_active()) == 1
    assert proposals.get(proposal_id)["status"] == "APPLIED"


def test_application_preserves_unrelated_knowledge(
    proposals,
    semantic,
    knowledge,
    messages,
):
    independent_id = semantic.add(
        "El usuario vive en Alicante.",
        [messages["independent"]],
    )

    original = semantic.get(independent_id)

    proposal_id = proposals.add(
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
        target_id=knowledge,
    )

    proposals.apply(
        proposal_id,
        reason="Weight changed",
    )

    assert semantic.get(independent_id) == original


# ==========================================================
# REJECTION
# ==========================================================

def test_reject_proposal(
    proposals,
    semantic,
    knowledge,
    messages,
):
    original = semantic.get(knowledge)

    proposal_id = proposals.add(
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
        target_id=knowledge,
    )

    proposals.reject(
        proposal_id,
        reason="Insufficient context",
    )

    proposal = proposals.get(proposal_id)

    assert proposal["status"] == "REJECTED"
    assert proposal["resolved_at"]

    assert proposal["resolution_reason"] == (
        "Insufficient context"
    )

    assert semantic.get(knowledge) == original
    assert proposals.get_pending() == []

    assert len(proposals.get_evidence(proposal_id)) == 1


def test_reject_add_does_not_create_knowledge(
    proposals,
    semantic,
    messages,
):
    proposal_id = proposals.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
        operation="ADD",
    )

    proposals.reject(
        proposal_id,
        reason="Not sufficiently verified",
    )

    assert semantic.get_active() == []


# ==========================================================
# INVALID RESOLUTIONS
# ==========================================================

@pytest.mark.parametrize("method", ["apply", "reject"])
def test_resolution_requires_reason(
    proposals,
    messages,
    method,
):
    proposal_id = proposals.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
        operation="ADD",
    )

    resolve = getattr(proposals, method)

    with pytest.raises(ValueError):
        resolve(
            proposal_id,
            reason="   ",
        )

    assert proposals.get(proposal_id)["status"] == "PENDING"


@pytest.mark.parametrize("method", ["apply", "reject"])
def test_resolve_nonexistent_proposal(proposals, method):
    resolve = getattr(proposals, method)

    with pytest.raises(ValueError):
        resolve(
            999,
            reason="Test resolution",
        )


@pytest.mark.parametrize(
    "first_method,second_method",
    [
        ("apply", "apply"),
        ("reject", "reject"),
        ("apply", "reject"),
        ("reject", "apply"),
    ],
)
def test_resolved_proposal_cannot_be_resolved_again(
    proposals,
    semantic,
    messages,
    first_method,
    second_method,
):
    proposal_id = proposals.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
        operation="ADD",
    )

    first = getattr(proposals, first_method)
    second = getattr(proposals, second_method)

    first(
        proposal_id,
        reason="First resolution",
    )

    original = proposals.get(proposal_id)
    active = semantic.get_active()

    with pytest.raises(ValueError):
        second(
            proposal_id,
            reason="Second resolution",
        )

    assert proposals.get(proposal_id) == original
    assert semantic.get_active() == active


# ==========================================================
# STALE PROPOSALS
# ==========================================================

@pytest.mark.parametrize(
    "operation",
    ["UPDATE", "CORRECT", "COMPLETE", "DUPLICATE"],
)
def test_stale_proposal_cannot_be_applied(
    proposals,
    semantic,
    knowledge,
    messages,
    operation,
):
    proposal_id = proposals.add(
        "Nala pesa 17 kilos.",
        [messages["correction"]],
        operation=operation,
        target_id=knowledge,
    )

    current_id = semantic.revise(
        knowledge,
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
    )

    with pytest.raises(ValueError):
        proposals.apply(
            proposal_id,
            reason="Attempt to apply stale proposal",
        )

    assert proposals.get(proposal_id)["status"] == "PENDING"

    assert semantic.get(knowledge)["status"] == "HISTORICAL"
    assert semantic.get(current_id)["status"] == "ACTIVE"

    assert len(semantic.get_active()) == 1


def test_competing_proposals_do_not_overwrite_new_version(
    proposals,
    semantic,
    knowledge,
    messages,
):
    first_id = proposals.add(
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
        target_id=knowledge,
    )

    second_id = proposals.add(
        "Nala pesa 17 kilos.",
        [messages["correction"]],
        operation="CORRECT",
        target_id=knowledge,
    )

    current_id = proposals.apply(
        first_id,
        reason="First change accepted",
    )

    with pytest.raises(ValueError):
        proposals.apply(
            second_id,
            reason="Second change attempted",
        )

    assert proposals.get(first_id)["status"] == "APPLIED"
    assert proposals.get(second_id)["status"] == "PENDING"

    assert semantic.get(current_id)["content"] == (
        "Nala pesa 18 kilos."
    )


# ==========================================================
# TRANSACTIONS
# ==========================================================

def test_proposal_creation_rolls_back_if_evidence_fails(
    database,
    proposals,
    messages,
):
    with closing(database.connect()) as connection:
        connection.executescript("""
            CREATE TRIGGER reject_proposal_evidence
            BEFORE INSERT ON semantic_proposal_evidence
            BEGIN
                SELECT RAISE(ABORT, 'Forced evidence failure');
            END;
        """)

    with pytest.raises(sqlite3.IntegrityError):
        proposals.add(
            "Nala pesa 16 kilos.",
            [messages["original"]],
            operation="ADD",
        )

    assert proposals.get_pending() == []


def install_resolution_failure(database):
    with closing(database.connect()) as connection:
        connection.executescript("""
            CREATE TRIGGER reject_proposal_resolution
            BEFORE UPDATE ON semantic_proposals
            WHEN new.status = 'APPLIED'
            BEGIN
                SELECT RAISE(ABORT, 'Forced resolution failure');
            END;
        """)


def test_add_application_rolls_back_if_resolution_fails(
    database,
    proposals,
    semantic,
    messages,
):
    proposal_id = proposals.add(
        "Nala pesa 16 kilos.",
        [messages["original"]],
        operation="ADD",
    )

    install_resolution_failure(database)

    with pytest.raises(sqlite3.IntegrityError):
        proposals.apply(
            proposal_id,
            reason="Test rollback",
        )

    assert semantic.get_active() == []
    assert proposals.get(proposal_id)["status"] == "PENDING"

    with closing(database.connect()) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM semantic_knowledge"
        ).fetchone()[0]

    assert count == 0


def test_revision_rolls_back_if_resolution_fails(
    database,
    proposals,
    semantic,
    knowledge,
    messages,
):
    original = semantic.get(knowledge)

    proposal_id = proposals.add(
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
        target_id=knowledge,
    )

    install_resolution_failure(database)

    with pytest.raises(sqlite3.IntegrityError):
        proposals.apply(
            proposal_id,
            reason="Test rollback",
        )

    assert semantic.get(knowledge) == original

    assert proposals.get(proposal_id)["status"] == "PENDING"

    with closing(database.connect()) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM semantic_knowledge"
        ).fetchone()[0]

    assert count == 1


def test_duplicate_rolls_back_if_resolution_fails(
    database,
    proposals,
    semantic,
    knowledge,
    messages,
):
    original_evidence = semantic.get_evidence(knowledge)

    proposal_id = proposals.add(
        "Nala pesa exactamente 16 kilos.",
        [messages["confirmation"]],
        operation="DUPLICATE",
        target_id=knowledge,
    )

    install_resolution_failure(database)

    with pytest.raises(sqlite3.IntegrityError):
        proposals.apply(
            proposal_id,
            reason="Test rollback",
        )

    assert semantic.get_evidence(knowledge) == original_evidence

    assert proposals.get(proposal_id)["status"] == "PENDING"


# ==========================================================
# PERSISTENCE
# ==========================================================

def test_proposal_repository_survives_reopening(
    database,
    proposals,
    semantic,
    knowledge,
    messages,
):
    proposal_id = proposals.add(
        "Nala pesa 18 kilos.",
        [messages["update"]],
        operation="UPDATE",
        target_id=knowledge,
    )

    reopened_database = Database(database.path)
    reopened_database.initialize()

    reopened = ProposalRepository(reopened_database)

    assert reopened.get(proposal_id)["status"] == "PENDING"

    new_id = reopened.apply(
        proposal_id,
        reason="Accepted after restart",
    )

    assert proposals.get(proposal_id)["status"] == "APPLIED"
    assert semantic.get(new_id)["status"] == "ACTIVE"
    assert semantic.get(knowledge)["status"] == "HISTORICAL"
