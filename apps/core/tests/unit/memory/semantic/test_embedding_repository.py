import pytest

from uuid import uuid4
from contextlib import closing

from celeste.memory.database import MemoryDatabase
from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.embedding_repository import SemanticEmbeddingRepository


@pytest.fixture
def databases(tmp_path):

    nico_id = str(uuid4())
    pablo_id = str(uuid4())

    nico_database = MemoryDatabase(
        tmp_path / f"{nico_id}.db",
        nico_id,
    )

    pablo_database = MemoryDatabase(
        tmp_path / f"{pablo_id}.db",
        pablo_id,
    )

    nico_database.create()
    pablo_database.create()

    return nico_database, pablo_database


@pytest.fixture
def database(databases):

    return databases[0]


@pytest.fixture
def repositories(databases):

    return (
        SemanticEmbeddingRepository(databases[0]),
        SemanticEmbeddingRepository(databases[1]),
    )


@pytest.fixture
def repository(repositories):

    return repositories[0]


@pytest.fixture
def observations(databases):

    nico = SemanticRepository(databases[0])
    pablo = SemanticRepository(databases[1])

    nico_observation = nico.add_observation(
        "Mi perra se llama Kenya.",
    )

    pablo_observation = pablo.add_observation(
        "Estoy estudiando medicina.",
    )

    return nico_observation, pablo_observation


def test_save_and_retrieve_embedding(
    repository,
    observations,
):

    observation_id, _ = observations

    vector = [0.1, 0.2, 0.3]

    repository.save(
        observation_id, "bge-m3", vector
    )

    stored = repository.get(
        observation_id, "bge-m3"
    )

    assert stored == pytest.approx(vector)


def test_missing_embedding(repository, observations):

    observation_id, _ = observations

    assert repository.get(
        observation_id, "bge-m3"
    ) is None


def test_update_existing_embedding(
    repository,
    observations,
):

    observation_id, _ = observations

    repository.save(
        observation_id, "bge-m3", [0.1, 0.2]
    )

    repository.save(
        observation_id, "bge-m3", [0.3, 0.4]
    )

    assert repository.get(
        observation_id, "bge-m3"
    ) == pytest.approx([0.3, 0.4])


def test_embeddings_are_isolated_by_model(
    repository,
    observations,
):

    observation_id, _ = observations

    repository.save(
        observation_id, "model-a", [0.1, 0.2]
    )

    repository.save(
        observation_id, "model-b", [0.3, 0.4]
    )

    assert repository.get(
        observation_id, "model-a"
    ) == pytest.approx([0.1, 0.2])

    assert repository.get(
        observation_id, "model-b"
    ) == pytest.approx([0.3, 0.4])


def test_empty_embedding_is_rejected(
    repository,
    observations,
):

    observation_id, _ = observations

    with pytest.raises(
        ValueError,
        match="Embedding cannot be empty",
    ):

        repository.save(
            observation_id, "bge-m3", []
        )


def test_embedding_survives_reopening(
    database,
    repository,
    observations,
):

    observation_id, _ = observations

    repository.save(
        observation_id, "bge-m3", [0.1, 0.2]
    )

    reopened_database = MemoryDatabase(
        database.path,
        database.user_id,
    )

    reopened_repository = SemanticEmbeddingRepository(
        reopened_database
    )

    assert reopened_repository.get(
        observation_id, "bge-m3"
    ) == pytest.approx([0.1, 0.2])


def test_embeddings_are_isolated_by_memory(
    repositories,
    observations,
):

    nico, pablo = repositories
    nico_observation, pablo_observation = observations

    assert nico_observation == pablo_observation

    nico.save(
        nico_observation,
        "bge-m3",
        [0.1, 0.2],
    )

    assert pablo.get(
        pablo_observation, "bge-m3"
    ) is None

    pablo.save(
        pablo_observation,
        "bge-m3",
        [0.3, 0.4],
    )

    assert nico.get(
        nico_observation, "bge-m3"
    ) == pytest.approx([0.1, 0.2])

    assert pablo.get(
        pablo_observation, "bge-m3"
    ) == pytest.approx([0.3, 0.4])


def test_cannot_create_embedding_for_observation_missing_locally(
    databases,
    repositories,
    observations,
):

    nico, pablo = repositories

    pablo_observations = SemanticRepository(
        databases[1]
    )

    observation_id = pablo_observations.add_observation(
        "Estoy en segundo curso.",
    )

    assert SemanticRepository(
        databases[0]
    ).get_observation(observation_id) is None

    with pytest.raises(
        ValueError,
        match="Observation not found",
    ):

        nico.save(
            observation_id,
            "bge-m3",
            [0.1, 0.2],
        )

    assert pablo.get(
        observation_id, "bge-m3"
    ) is None


def test_updating_embedding_does_not_affect_other_memory(
    repositories,
    observations,
):

    nico, pablo = repositories
    nico_observation, pablo_observation = observations

    assert nico_observation == pablo_observation

    nico.save(
        nico_observation,
        "bge-m3",
        [0.1, 0.2],
    )

    pablo.save(
        pablo_observation,
        "bge-m3",
        [0.3, 0.4],
    )

    pablo.save(
        pablo_observation,
        "bge-m3",
        [0.9, 0.9],
    )

    assert nico.get(
        nico_observation, "bge-m3"
    ) == pytest.approx([0.1, 0.2])

    assert pablo.get(
        pablo_observation, "bge-m3"
    ) == pytest.approx([0.9, 0.9])


def test_cannot_save_embedding_for_unknown_observation(
    repository,
):

    with pytest.raises(
        ValueError,
        match="Observation not found",
    ):

        repository.save(
            999,
            "bge-m3",
            [0.1, 0.2],
        )


def test_unknown_observation_returns_none(repository):

    assert repository.get(
        999, "bge-m3"
    ) is None


def test_wrong_owner_cannot_access_embedding(
    database,
    repository,
    observations,
):

    observation_id, _ = observations

    repository.save(
        observation_id,
        "bge-m3",
        [0.1, 0.2],
    )

    wrong_repository = SemanticEmbeddingRepository(
        MemoryDatabase(
            database.path,
            str(uuid4()),
        )
    )

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):

        wrong_repository.get(
            observation_id,
            "bge-m3",
        )

    with pytest.raises(
        RuntimeError,
        match="Memory owner mismatch",
    ):

        wrong_repository.save(
            observation_id,
            "bge-m3",
            [0.9, 0.9],
        )

    assert repository.get(
        observation_id, "bge-m3"
    ) == pytest.approx([0.1, 0.2])


def test_embedding_can_change_dimensions(
    repository,
    observations,
):

    observation_id, _ = observations

    repository.save(
        observation_id, "bge-m3", [0.1, 0.2]
    )

    repository.save(
        observation_id, "bge-m3", [0.3, 0.4, 0.5]
    )

    assert repository.get(
        observation_id, "bge-m3"
    ) == pytest.approx([0.3, 0.4, 0.5])


def test_embedding_is_stored_as_float32(
    database,
    repository,
    observations,
):

    observation_id, _ = observations

    repository.save(
        observation_id,
        "bge-m3",
        [0.1, 0.2, 0.3],
    )

    with closing(database.connect()) as connection:

        row = connection.execute("""
            SELECT
                dimensions,
                length(vector) AS vector_size,
                typeof(vector) AS vector_type
            FROM semantic_embeddings
            WHERE semantic_observations_id = ?
        """, (observation_id,)).fetchone()

    assert row["dimensions"] == 3
    assert row["vector_size"] == 12
    assert row["vector_type"] == "blob"


def test_embedding_is_deleted_with_observation(
    database,
    repository,
    observations,
):

    observation_id, _ = observations

    repository.save(
        observation_id,
        "bge-m3",
        [0.1, 0.2],
    )

    with closing(database.connect()) as connection:

        connection.execute("""
            DELETE FROM semantic_observations
            WHERE id = ?
        """, (observation_id,))

        connection.commit()

    assert repository.get(
        observation_id, "bge-m3"
    ) is None

def test_embeddings_are_isolated_by_memory_type(
    database,
    repository,
    observations,
):

    from celeste.memory.episodic.repository import EpisodicRepository
    from celeste.memory.episodic.embedding_repository import EmbeddingRepository

    episodic = EpisodicRepository(database)

    episodic_embeddings = EmbeddingRepository(
        database
    )

    observation_id, _ = observations

    message_id = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    assert message_id == observation_id

    episodic_embeddings.save(
        message_id,
        "bge-m3",
        [0.1, 0.2],
    )

    assert repository.get(
        observation_id,
        "bge-m3",
    ) is None

    repository.save(
        observation_id,
        "bge-m3",
        [0.8, 0.9],
    )

    assert episodic_embeddings.get(
        message_id,
        "bge-m3",
    ) == pytest.approx([0.1, 0.2])

    assert repository.get(
        observation_id,
        "bge-m3",
    ) == pytest.approx([0.8, 0.9])


def test_cannot_use_episodic_message_as_observation(
    database,
    repository,
):

    from celeste.memory.episodic.repository import EpisodicRepository

    episodic = EpisodicRepository(database)

    message_id = episodic.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    with pytest.raises(
        ValueError,
        match="Observation not found",
    ):

        repository.save(
            message_id,
            "bge-m3",
            [0.1, 0.2],
        )