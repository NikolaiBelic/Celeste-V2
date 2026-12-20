import json

from io import StringIO
from unittest.mock import Mock
from uuid import uuid4

import pytest

from celeste.application.runtime import create_runtime
from celeste.config.settings import Settings

from celeste.providers.fake import FakeLLMProvider
from celeste.embeddings.ollama import OllamaEmbeddingProvider

from celeste.ipc.application import create_application_server
from celeste.ipc.desktop import create_desktop_server
from celeste.ipc.server import serve_async

from celeste.memory.database import MemoryDatabase

from celeste.memory.episodic.repository import (
    EpisodicRepository,
)

from celeste.memory.episodic.embedding_repository import (
    EmbeddingRepository,
)

from celeste.memory.semantic.learning_repository import (
    LearningRepository,
)

from celeste.memory.semantic.repository import (
    SemanticRepository,
)

from celeste.memory.semantic.embedding_repository import (
    SemanticEmbeddingRepository,
)


@pytest.fixture
def runtime(tmp_path):

    settings = Settings(
        environment="dev",
        data_dir=tmp_path / "dev",
    )

    provider = FakeLLMProvider()

    embeddings = Mock(
        spec=OllamaEmbeddingProvider
    )

    embeddings.model = "bge-m3"

    return create_runtime(
        settings,
        provider,
        embeddings,
    )


async def call(
    server,
    method,
    params=None,
):

    response, should_shutdown = (
        await server.handle_request({
            "id": "test",
            "method": method,
            "params": params or {},
        })
    )

    assert not should_shutdown

    return response


@pytest.mark.asyncio
async def test_application_reports_initial_setup(runtime):

    server = create_application_server(runtime)

    response = await call(
        server,
        "application.status",
    )

    assert response["result"] == {
        "setup_state": "initial_setup_required",
        "active_user": None,
    }

    await server.close()


@pytest.mark.asyncio
async def test_application_registers_initial_admin(runtime):

    server = create_application_server(runtime)

    response = await call(
        server,
        "users.register_initial_admin",
        {
            "display_name": "Nico",
        },
    )

    user = response["result"]["user"]

    assert user["display_name"] == "Nico"
    assert user["is_admin"] is True

    status = await call(
        server,
        "application.status",
    )

    assert status["result"] == {
        "setup_state": "ready",
        "active_user": None,
    }

    await server.close()


@pytest.mark.asyncio
async def test_application_lists_and_selects_users(runtime):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    server = create_application_server(runtime)

    response = await call(
        server,
        "users.list",
    )

    assert response["result"]["users"] == [
        {
            "id": user.id,
            "display_name": "Nico",
            "is_admin": True,
        }
    ]

    response = await call(
        server,
        "users.select",
        {
            "user_id": user.id,
        },
    )

    assert response["result"]["user"]["id"] == user.id

    status = await call(
        server,
        "application.status",
    )

    assert (
        status["result"]["active_user"]["id"]
        == user.id
    )

    await server.close()


@pytest.mark.asyncio
async def test_application_registers_additional_user(runtime):

    admin = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(admin.id)

    server = create_application_server(runtime)

    response = await call(
        server,
        "users.register",
        {
            "display_name": "Laura",
        },
    )

    user = response["result"]["user"]

    assert user["display_name"] == "Laura"
    assert user["is_admin"] is False

    assert len(runtime.list_users()) == 2

    assert runtime.active_user == admin

    await server.close()


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("users.select", {}),
        ("users.select", {"user_id": 123}),
        ("users.select", {"user_id": " "}),
        ("users.list", {"unexpected": True}),
        (
            "users.register_initial_admin",
            {"display_name": ""},
        ),
    ],
)
@pytest.mark.asyncio
async def test_application_rejects_invalid_params(
    runtime,
    method,
    params,
):

    server = create_application_server(runtime)

    response = await call(
        server,
        method,
        params,
    )

    assert response["error"]["code"] == (
        "INVALID_PARAMS"
    )

    await server.close()


@pytest.mark.asyncio
async def test_application_rejects_unknown_user(runtime):

    await runtime.register_initial_admin("Nico")

    server = create_application_server(runtime)

    response = await call(
        server,
        "users.select",
        {
            "user_id": str(uuid4()),
        },
    )

    assert response["error"]["code"] == "NOT_FOUND"

    assert runtime.active_user is None

    await server.close()


@pytest.mark.asyncio
async def test_ipc_shutdown_closes_application_runtime(runtime):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    output = StringIO()

    await serve_async(
        StringIO(
            '{"id":"1","method":"system.shutdown"}\n'
        ),
        output,
        server,
    )

    response = json.loads(
        output.getvalue()
    )

    assert response["result"]["status"] == (
        "shutting_down"
    )

    assert runtime.is_closed
    assert runtime.active_user is None


def test_desktop_rejects_prod_before_initializing_storage(
    tmp_path,
):

    settings = Settings(
        environment="prod",
        data_dir=tmp_path / "prod",
    )

    with pytest.raises(
        RuntimeError,
        match="only in DEV",
    ):

        create_desktop_server(settings)

    assert not settings.data_dir.exists()

def inspection_params(user_id, **overrides):

    return {
        "user_id": user_id,
        "limit": 50,
        "before_id": None,
        "role": None,
        **overrides,
    }


@pytest.mark.asyncio
async def test_ipc_serializes_episodic_inspection(
    runtime,
    tmp_path,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    database = MemoryDatabase(
        tmp_path / "dev" / "memories" / f"{user.id}.db",
        user.id,
    )

    repository = EpisodicRepository(database)

    message_id = repository.add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    EmbeddingRepository(database).save(
        message_id,
        "bge-m3",
        [0.1, 0.2, 0.3],
    )

    learning = LearningRepository(database)

    result = learning.record_result(
        message_id,
        "La perra del usuario se llama Kenya.",
    )

    server = create_application_server(runtime)

    payload = {
        "id": "inspection-1",
        "method": "memory.episodic.list",
        "params": inspection_params(user.id),
    }

    output = StringIO()

    await serve_async(
        StringIO(json.dumps(payload) + "\n"),
        output,
        server,
    )

    response = json.loads(
        output.getvalue()
    )

    assert response["id"] == "inspection-1"

    page = response["result"]

    assert page["user_id"] == user.id
    assert page["total"] == 1
    assert page["next_before_id"] is None

    assert len(page["messages"]) == 1

    message = page["messages"][0]

    assert message["id"] == message_id
    assert message["role"] == "user"

    assert message["content"] == (
        "Mi perra se llama Kenya."
    )

    assert len(message["embeddings"]) == 1

    embedding = message["embeddings"][0]

    assert embedding["model"] == "bge-m3"
    assert embedding["dimensions"] == 3
    assert "vector" not in embedding

    assert message["learning"]["outcome"] == (
        "LEARNED"
    )

    assert message["learning"]["observation_id"] == (
        result["semantic_observations_id"]
    )


@pytest.mark.asyncio
async def test_ipc_inspection_pagination_and_filter(
    runtime,
    tmp_path,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    database = MemoryDatabase(
        tmp_path / "dev" / "memories" / f"{user.id}.db",
        user.id,
    )

    repository = EpisodicRepository(database)

    first_id = repository.add_message(
        "user",
        "Primer mensaje.",
    )

    repository.add_message(
        "assistant",
        "Respuesta.",
    )

    last_id = repository.add_message(
        "user",
        "Segundo mensaje.",
    )

    server = create_application_server(runtime)

    first_response = await call(
        server,
        "memory.episodic.list",
        inspection_params(
            user.id,
            limit=1,
            role="user",
        ),
    )

    first_page = first_response["result"]

    assert first_page["total"] == 2

    assert first_page["messages"][0]["id"] == (
        last_id
    )

    assert first_page["next_before_id"] == last_id

    second_response = await call(
        server,
        "memory.episodic.list",
        inspection_params(
            user.id,
            limit=1,
            role="user",
            before_id=last_id,
        ),
    )

    second_page = second_response["result"]

    assert second_page["messages"][0]["id"] == (
        first_id
    )

    assert second_page["next_before_id"] is None

    await server.close()


@pytest.mark.asyncio
async def test_ipc_inspection_requires_active_user(
    runtime,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    server = create_application_server(runtime)

    response = await call(
        server,
        "memory.episodic.list",
        inspection_params(user.id),
    )

    assert response["error"]["code"] == (
        "NO_ACTIVE_USER"
    )

    assert "result" not in response

    await server.close()


@pytest.mark.asyncio
async def test_ipc_inspection_rejects_session_mismatch(
    runtime,
):

    first = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(first.id)

    second = await runtime.register_user(
        "Pablo"
    )

    server = create_application_server(runtime)

    response = await call(
        server,
        "memory.episodic.list",
        inspection_params(second.id),
    )

    assert response["error"]["code"] == (
        "SESSION_MISMATCH"
    )

    assert "result" not in response

    await server.close()


@pytest.mark.parametrize(
    "param_overrides",
    [
        {"limit": 0},
        {"limit": 201},
        {"limit": True},
        {"limit": "10"},
        {"before_id": 0},
        {"before_id": -1},
        {"before_id": True},
        {"before_id": 2**63},
        {"role": "system"},
        {"user_id": ""},
        {"user_id": 123},
        {"unexpected": True},
    ],
)
@pytest.mark.asyncio
async def test_ipc_inspection_rejects_invalid_params(
    runtime,
    param_overrides,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    params = inspection_params(user.id)
    params.update(param_overrides)

    response = await call(
        server,
        "memory.episodic.list",
        params,
    )

    assert response["error"]["code"] == (
        "INVALID_PARAMS"
    )

    assert "result" not in response

    health = await call(
        server,
        "system.health",
    )

    assert health["result"]["status"] == "ok"

    await server.close()


@pytest.mark.parametrize(
    "missing_param",
    [
        "user_id",
        "limit",
        "before_id",
        "role",
    ],
)
@pytest.mark.asyncio
async def test_ipc_inspection_rejects_missing_params(
    runtime,
    missing_param,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    params = inspection_params(user.id)

    del params[missing_param]

    response = await call(
        server,
        "memory.episodic.list",
        params,
    )

    assert response["error"]["code"] == (
        "INVALID_PARAMS"
    )

    await server.close()

def semantic_params(user_id, **overrides):

    return {
        "user_id": user_id,
        "limit": 50,
        "before_id": None,
        **overrides,
    }


def evidence_params(user_id, **overrides):

    return {
        "user_id": user_id,
        "observation_id": 1,
        "limit": 50,
        "after_id": None,
        **overrides,
    }


@pytest.mark.asyncio
async def test_ipc_serializes_semantic_inspection(
    runtime,
    tmp_path,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    database = MemoryDatabase(
        tmp_path / "dev" / "memories" / f"{user.id}.db",
        user.id,
    )

    message_id = EpisodicRepository(
        database
    ).add_message(
        "user",
        "Mi perra se llama Kenya.",
    )

    result = LearningRepository(
        database
    ).record_result(
        message_id,
        "La perra del usuario se llama Kenya.",
    )

    observation_id = result[
        "semantic_observations_id"
    ]

    SemanticEmbeddingRepository(database).save(
        observation_id,
        "bge-m3",
        [0.1, 0.2, 0.3],
    )

    server = create_application_server(runtime)

    requests = [
        {
            "id": "semantic",
            "method": "memory.semantic.list",
            "params": semantic_params(user.id),
        },
        {
            "id": "evidence",
            "method": "memory.semantic.evidence",
            "params": evidence_params(
                user.id,
                observation_id=observation_id,
            ),
        },
    ]

    output = StringIO()

    await serve_async(
        StringIO(
            "".join(
                json.dumps(payload) + "\n"
                for payload in requests
            )
        ),
        output,
        server,
    )

    responses = [
        json.loads(line)
        for line in output.getvalue().splitlines()
    ]

    assert len(responses) == 2

    assert responses[0]["id"] == "semantic"
    assert responses[1]["id"] == "evidence"

    page = responses[0]["result"]

    assert page["user_id"] == user.id
    assert page["total"] == 1

    observation = page["observations"][0]

    assert observation["id"] == observation_id
    assert observation["evidence_count"] == 1

    assert observation["content"] == (
        "La perra del usuario se llama Kenya."
    )

    assert observation["learning_source"]["message_id"] == (
        message_id
    )

    embedding = observation["embeddings"][0]

    assert embedding["model"] == "bge-m3"
    assert embedding["dimensions"] == 3
    assert "vector" not in embedding

    evidence = responses[1]["result"]

    assert evidence["user_id"] == user.id
    assert evidence["observation_id"] == observation_id
    assert evidence["total"] == 1

    assert evidence["messages"][0]["id"] == message_id

    assert evidence["messages"][0]["content"] == (
        "Mi perra se llama Kenya."
    )


@pytest.mark.asyncio
async def test_ipc_semantic_pagination(
    runtime,
    tmp_path,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    database = MemoryDatabase(
        tmp_path / "dev" / "memories" / f"{user.id}.db",
        user.id,
    )

    repository = SemanticRepository(database)

    first_id = repository.add_observation(
        "Primera observación."
    )

    second_id = repository.add_observation(
        "Segunda observación."
    )

    server = create_application_server(runtime)

    first = await call(
        server,
        "memory.semantic.list",
        semantic_params(
            user.id,
            limit=1,
        ),
    )

    page = first["result"]

    assert page["total"] == 2

    assert page["observations"][0]["id"] == second_id

    assert page["next_before_id"] == second_id

    second = await call(
        server,
        "memory.semantic.list",
        semantic_params(
            user.id,
            limit=1,
            before_id=page["next_before_id"],
        ),
    )

    assert second["result"]["observations"][0]["id"] == (
        first_id
    )

    assert second["result"]["next_before_id"] is None

    await server.close()


@pytest.mark.asyncio
async def test_ipc_evidence_pagination(
    runtime,
    tmp_path,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    database = MemoryDatabase(
        tmp_path / "dev" / "memories" / f"{user.id}.db",
        user.id,
    )

    episodic = EpisodicRepository(database)

    ids = [
        episodic.add_message(
            "user",
            f"Mensaje {index}",
        )
        for index in range(2)
    ]

    observation_id = SemanticRepository(
        database
    ).add_observation(
        "Observación de prueba.",
        evidence_message_ids=ids,
    )

    server = create_application_server(runtime)

    first = await call(
        server,
        "memory.semantic.evidence",
        evidence_params(
            user.id,
            observation_id=observation_id,
            limit=1,
        ),
    )

    page = first["result"]

    assert page["total"] == 2
    assert page["messages"][0]["id"] == ids[0]
    assert page["next_after_id"] == ids[0]

    second = await call(
        server,
        "memory.semantic.evidence",
        evidence_params(
            user.id,
            observation_id=observation_id,
            limit=1,
            after_id=page["next_after_id"],
        ),
    )

    assert second["result"]["messages"][0]["id"] == ids[1]

    assert second["result"]["next_after_id"] is None

    await server.close()


@pytest.mark.asyncio
async def test_ipc_semantic_unknown_observation(
    runtime,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    response = await call(
        server,
        "memory.semantic.evidence",
        evidence_params(
            user.id,
            observation_id=999,
        ),
    )

    assert response["error"]["code"] == "NOT_FOUND"
    assert "result" not in response

    await server.close()


@pytest.mark.parametrize(
    ("method", "parameter_factory"),
    [
        ("memory.semantic.list", semantic_params),
        ("memory.semantic.evidence", evidence_params),
    ],
)
@pytest.mark.asyncio
async def test_ipc_semantic_requires_active_user(
    runtime,
    method,
    parameter_factory,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    server = create_application_server(runtime)

    response = await call(
        server,
        method,
        parameter_factory(user.id),
    )

    assert response["error"]["code"] == (
        "NO_ACTIVE_USER"
    )

    assert "result" not in response

    await server.close()


@pytest.mark.parametrize(
    ("method", "parameter_factory"),
    [
        ("memory.semantic.list", semantic_params),
        ("memory.semantic.evidence", evidence_params),
    ],
)
@pytest.mark.asyncio
async def test_ipc_semantic_rejects_session_mismatch(
    runtime,
    method,
    parameter_factory,
):

    first = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(first.id)

    second = await runtime.register_user(
        "Pablo"
    )

    server = create_application_server(runtime)

    response = await call(
        server,
        method,
        parameter_factory(second.id),
    )

    assert response["error"]["code"] == (
        "SESSION_MISMATCH"
    )

    assert "result" not in response

    await server.close()


@pytest.mark.parametrize(
    ("method", "parameter_factory", "overrides"),
    [
        (
            "memory.semantic.list",
            semantic_params,
            {"limit": 0},
        ),
        (
            "memory.semantic.list",
            semantic_params,
            {"limit": 201},
        ),
        (
            "memory.semantic.list",
            semantic_params,
            {"before_id": 2**63},
        ),
        (
            "memory.semantic.list",
            semantic_params,
            {"user_id": ""},
        ),
        (
            "memory.semantic.list",
            semantic_params,
            {"unexpected": True},
        ),
        (
            "memory.semantic.evidence",
            evidence_params,
            {"observation_id": 0},
        ),
        (
            "memory.semantic.evidence",
            evidence_params,
            {"observation_id": True},
        ),
        (
            "memory.semantic.evidence",
            evidence_params,
            {"observation_id": 2**63},
        ),
        (
            "memory.semantic.evidence",
            evidence_params,
            {"after_id": -1},
        ),
        (
            "memory.semantic.evidence",
            evidence_params,
            {"limit": "10"},
        ),
        (
            "memory.semantic.evidence",
            evidence_params,
            {"user_id": 123},
        ),
        (
            "memory.semantic.evidence",
            evidence_params,
            {"unexpected": True},
        ),
    ],
)
@pytest.mark.asyncio
async def test_ipc_semantic_rejects_invalid_params(
    runtime,
    method,
    parameter_factory,
    overrides,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    params = parameter_factory(user.id)
    params.update(overrides)

    response = await call(
        server,
        method,
        params,
    )

    assert response["error"]["code"] == (
        "INVALID_PARAMS"
    )

    assert "result" not in response

    health = await call(
        server,
        "system.health",
    )

    assert health["result"]["status"] == "ok"

    await server.close()


@pytest.mark.parametrize(
    ("method", "parameter_factory", "missing"),
    [
        ("memory.semantic.list", semantic_params, "user_id"),
        ("memory.semantic.list", semantic_params, "limit"),
        ("memory.semantic.list", semantic_params, "before_id"),
        ("memory.semantic.evidence", evidence_params, "user_id"),
        ("memory.semantic.evidence", evidence_params, "observation_id"),
        ("memory.semantic.evidence", evidence_params, "limit"),
        ("memory.semantic.evidence", evidence_params, "after_id"),
    ],
)
@pytest.mark.asyncio
async def test_ipc_semantic_rejects_missing_params(
    runtime,
    method,
    parameter_factory,
    missing,
):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    params = parameter_factory(user.id)

    del params[missing]

    response = await call(
        server,
        method,
        params,
    )

    assert response["error"]["code"] == (
        "INVALID_PARAMS"
    )

    await server.close()