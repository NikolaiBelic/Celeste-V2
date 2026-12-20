from unittest.mock import Mock

import pytest

from celeste.application.inference_settings import (
    InferenceSettingsService,
)

from celeste.application.runtime import create_runtime

from celeste.config.inference import (
    OllamaInferenceConfig,
    GeminiInferenceConfig,
)

from celeste.config.inference_store import (
    InferenceConfigStore,
)

from celeste.config.settings import Settings

from celeste.embeddings.ollama import (
    OllamaEmbeddingProvider,
)

from celeste.ipc.application import (
    create_application_server,
)

from celeste.providers.fake import FakeLLMProvider


@pytest.fixture
def configuration(tmp_path):

    settings = Settings(
        environment="dev",
        data_dir=tmp_path / "dev",
    )

    store = InferenceConfigStore(
        settings.inference_path
    )

    service = InferenceSettingsService(
        active=settings.inference,
        store=store,
    )

    embeddings = Mock(
        spec=OllamaEmbeddingProvider
    )

    embeddings.model = "bge-m3"

    runtime = create_runtime(
        settings,
        FakeLLMProvider(),
        embeddings,
        inference_settings=service,
    )

    return runtime, store


async def call(
    server,
    method,
    params,
):

    response, should_shutdown = (
        await server.handle_request({
            "id": "test",
            "method": method,
            "params": params,
        })
    )

    assert not should_shutdown

    return response


async def select_admin(runtime):

    user = await runtime.register_initial_admin(
        "Nico"
    )

    await runtime.select_user(user.id)

    return user


@pytest.mark.asyncio
async def test_reports_active_and_saved_configuration(
    configuration,
):

    runtime, store = configuration

    admin = await select_admin(runtime)

    server = create_application_server(runtime)

    response = await call(
        server,
        "inference.settings.get",
        {"user_id": admin.id},
    )

    config = store.serialize(
        OllamaInferenceConfig()
    )

    assert response["result"] == {
        "active": config,
        "saved": config,
        "restart_required": False,
    }

    assert not store.path.exists()

    await server.close()


@pytest.mark.asyncio
async def test_update_preserves_active_configuration(
    configuration,
):

    runtime, store = configuration

    admin = await select_admin(runtime)

    server = create_application_server(runtime)

    config = OllamaInferenceConfig(
        model="another-model",
    )

    response = await call(
        server,
        "inference.settings.update",
        {
            "user_id": admin.id,
            "config": store.serialize(config),
        },
    )

    result = response["result"]

    assert result["active"]["model"] == "gemma4:12b"

    assert result["saved"]["model"] == "another-model"

    assert result["restart_required"] is True

    assert store.load() == config

    await server.close()


@pytest.mark.asyncio
async def test_restore_active_configuration_removes_restart(
    configuration,
):

    runtime, store = configuration

    admin = await select_admin(runtime)

    server = create_application_server(runtime)

    store.save(
        OllamaInferenceConfig(
            model="another-model"
        )
    )

    response = await call(
        server,
        "inference.settings.update",
        {
            "user_id": admin.id,
            "config": store.serialize(
                OllamaInferenceConfig()
            ),
        },
    )

    assert response["result"]["restart_required"] is False

    await server.close()


@pytest.mark.asyncio
async def test_rejects_missing_active_user(
    configuration,
):

    runtime, store = configuration

    server = create_application_server(runtime)

    response = await call(
        server,
        "inference.settings.get",
        {"user_id": "unknown"},
    )

    assert response["error"]["code"] == (
        "NO_ACTIVE_USER"
    )

    assert not store.path.exists()

    await server.close()


@pytest.mark.asyncio
async def test_rejects_session_mismatch(
    configuration,
):

    runtime, store = configuration

    await select_admin(runtime)

    server = create_application_server(runtime)

    response = await call(
        server,
        "inference.settings.get",
        {"user_id": "another-user"},
    )

    assert response["error"]["code"] == (
        "SESSION_MISMATCH"
    )

    await server.close()


@pytest.mark.parametrize(
    "method",
    [
        "inference.settings.get",
        "inference.settings.update",
    ],
)
@pytest.mark.asyncio
async def test_non_admin_cannot_manage_settings(
    configuration,
    method,
):

    runtime, store = configuration

    await select_admin(runtime)

    user = await runtime.register_user("Pablo")

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    params = {
        "user_id": user.id,
    }

    if method.endswith(".update"):

        params["config"] = store.serialize(
            OllamaInferenceConfig(
                model="another-model"
            )
        )

    response = await call(
        server,
        method,
        params,
    )

    assert response["error"]["code"] == "FORBIDDEN"

    assert not store.path.exists()

    await server.close()


@pytest.mark.parametrize(
    "config",
    [
        GeminiInferenceConfig(
            model="gemini-test",
        ),
        OllamaInferenceConfig(
            host="http://example.com:11434",
        ),
    ],
)
@pytest.mark.asyncio
async def test_remote_providers_are_disabled(
    configuration,
    config,
):

    runtime, store = configuration

    admin = await select_admin(runtime)

    server = create_application_server(runtime)

    response = await call(
        server,
        "inference.settings.update",
        {
            "user_id": admin.id,
            "config": store.serialize(config),
        },
    )

    assert response["error"]["code"] == (
        "INVALID_PARAMS"
    )

    assert not store.path.exists()

    await server.close()


@pytest.mark.asyncio
async def test_invalid_configuration_is_not_saved(
    configuration,
):

    runtime, store = configuration

    admin = await select_admin(runtime)

    server = create_application_server(runtime)

    payload = store.serialize(
        OllamaInferenceConfig()
    )

    payload["num_ctx"] = -1

    response = await call(
        server,
        "inference.settings.update",
        {
            "user_id": admin.id,
            "config": payload,
        },
    )

    assert response["error"]["code"] == (
        "INVALID_PARAMS"
    )

    assert not store.path.exists()

    await server.close()


@pytest.mark.asyncio
async def test_invalid_saved_configuration_is_preserved(
    configuration,
):

    runtime, store = configuration

    admin = await select_admin(runtime)

    store.path.parent.mkdir(
        parents=True
    )

    store.path.write_text(
        "{broken",
        encoding="utf-8",
    )

    server = create_application_server(runtime)

    response = await call(
        server,
        "inference.settings.update",
        {
            "user_id": admin.id,
            "config": store.serialize(
                OllamaInferenceConfig()
            ),
        },
    )

    assert response["error"]["code"] == (
        "SETTINGS_UNAVAILABLE"
    )

    assert store.path.read_text(
        encoding="utf-8"
    ) == "{broken"

    await server.close()


def test_prod_rejects_settings_management(
    tmp_path,
):

    settings = Settings(
        environment="prod",
        data_dir=tmp_path / "prod",
    )

    service = InferenceSettingsService(
        settings.inference,
        InferenceConfigStore(
            settings.inference_path
        ),
    )

    with pytest.raises(
        ValueError,
        match="only enabled in DEV",
    ):

        create_runtime(
            settings,
            FakeLLMProvider(),
            Mock(spec=OllamaEmbeddingProvider),
            inference_settings=service,
        )

    assert not settings.data_dir.exists()

@pytest.mark.asyncio
async def test_lists_installed_models(
    configuration,
    monkeypatch,
):

    from unittest.mock import AsyncMock

    from celeste.providers.catalog import (
        InstalledModel,
        ModelCatalog,
    )

    runtime, store = configuration

    admin = await select_admin(runtime)

    catalog = ModelCatalog(
        provider="ollama",
        host="http://localhost:11434",
        models=(
            InstalledModel(
                name="gemma4:12b",
                size_bytes=8000000000,
                parameter_size="12B",
                quantization="Q4_K_M",
                capabilities=("completion",),
                selectable=True,
            ),
        ),
    )

    service = AsyncMock()

    service.list_models.return_value = catalog

    monkeypatch.setattr(
        "celeste.application.inference_settings.OllamaModelCatalog",
        Mock(return_value=service),
    )

    server = create_application_server(runtime)

    response = await call(
        server,
        "inference.models.list",
        {"user_id": admin.id},
    )

    assert response["result"] == catalog.to_dict()

    assert not store.path.exists()

    await server.close()


@pytest.mark.asyncio
async def test_non_admin_cannot_list_models(
    configuration,
):

    runtime, store = configuration

    await select_admin(runtime)

    user = await runtime.register_user("Pablo")

    await runtime.select_user(user.id)

    server = create_application_server(runtime)

    response = await call(
        server,
        "inference.models.list",
        {"user_id": user.id},
    )

    assert response["error"]["code"] == "FORBIDDEN"

    await server.close()


@pytest.mark.asyncio
async def test_unavailable_catalog_returns_ipc_error(
    configuration,
    monkeypatch,
):

    from unittest.mock import AsyncMock

    from celeste.providers.catalog import (
        ModelCatalogUnavailableError,
    )

    runtime, store = configuration

    admin = await select_admin(runtime)

    service = AsyncMock()

    service.list_models.side_effect = (
        ModelCatalogUnavailableError(
            "Catalog unavailable"
        )
    )

    monkeypatch.setattr(
        "celeste.application.inference_settings.OllamaModelCatalog",
        Mock(return_value=service),
    )

    server = create_application_server(runtime)

    response = await call(
        server,
        "inference.models.list",
        {"user_id": admin.id},
    )

    assert response["error"]["code"] == (
        "MODEL_CATALOG_UNAVAILABLE"
    )

    await server.close()