from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from celeste.providers.catalog import (
    ModelCatalogUnavailableError,
    OllamaModelCatalog,
)


@contextmanager
def mock_catalog(client):

    async def show(host, name):

        return vars(await client.show(name))

    with patch(
        "celeste.providers.catalog.AsyncClient",
        return_value=client,
    ), patch(
        "celeste.providers.catalog._show_model",
        side_effect=show,
    ):

        yield


def model(name, size):

    return SimpleNamespace(
        model=name,
        size=size,
        details=SimpleNamespace(
            parameter_size="12B",
            quantization_level="Q4_K_M",
        ),
    )


@pytest.mark.asyncio
async def test_catalog_reports_model_capabilities():

    client = AsyncMock()

    client.list.return_value = SimpleNamespace(
        models=[
            model("gemma4:12b", 8000000000),
            model("bge-m3:latest", 1200000000),
        ],
    )

    client.show.side_effect = [
        SimpleNamespace(
            capabilities=[
                "completion",
                "thinking",
                "vision",
            ],
        ),
        SimpleNamespace(
            capabilities=["embedding"],
        ),
    ]

    with mock_catalog(client):

        catalog = await OllamaModelCatalog(
            "http://localhost:11434"
        ).list_models()

    models = {
        item.name: item
        for item in catalog.models
    }

    assert models["gemma4:12b"].selectable is True

    assert models["bge-m3:latest"].selectable is False

    assert models["gemma4:12b"].size_bytes == 8000000000

    assert models["gemma4:12b"].quantization == "Q4_K_M"

    assert models["bge-m3:latest"].capabilities == (
        "embedding",
    )

    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_empty_catalog():

    client = AsyncMock()

    client.list.return_value = SimpleNamespace(
        models=[],
    )

    with mock_catalog(client):

        catalog = await OllamaModelCatalog(
            "http://localhost:11434"
        ).list_models()

    assert catalog.models == ()

    client.show.assert_not_awaited()

    client.close.assert_awaited_once()


@pytest.mark.parametrize(
    "name",
    [
        "some-model:cloud",
        "some-model:20b-cloud",
    ],
)
@pytest.mark.asyncio
async def test_cloud_named_models_are_not_selectable(
    name,
):

    client = AsyncMock()

    client.list.return_value = SimpleNamespace(
        models=[model(name, 0)],
    )

    client.show.return_value = SimpleNamespace(
        capabilities=["completion"],
    )

    with mock_catalog(client):

        catalog = await OllamaModelCatalog(
            "http://localhost:11434"
        ).list_models()

    assert catalog.models[0].selectable is False


@pytest.mark.asyncio
async def test_unknown_capabilities_are_not_selectable():

    client = AsyncMock()

    client.list.return_value = SimpleNamespace(
        models=[model("unknown-model", 100)],
    )

    client.show.return_value = SimpleNamespace()

    with mock_catalog(client):

        catalog = await OllamaModelCatalog(
            "http://localhost:11434"
        ).list_models()

    assert catalog.models[0].selectable is False


@pytest.mark.asyncio
async def test_catalog_reports_unavailable_server():

    client = AsyncMock()

    client.list.side_effect = ConnectionError()

    with mock_catalog(client):

        with pytest.raises(
            ModelCatalogUnavailableError
        ):

            await OllamaModelCatalog(
                "http://localhost:11434"
            ).list_models()

    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_catalog_does_not_ignore_failed_metadata():

    client = AsyncMock()

    client.list.return_value = SimpleNamespace(
        models=[model("example", 100)],
    )

    client.show.side_effect = RuntimeError()

    with mock_catalog(client):

        with pytest.raises(
            ModelCatalogUnavailableError
        ):

            await OllamaModelCatalog(
                "http://localhost:11434"
            ).list_models()

    client.close.assert_awaited_once()

@pytest.mark.asyncio
async def test_catalog_accepts_integer_size_subclasses():

    class ModelSize(int):
        pass

    client = AsyncMock()

    client.list.return_value = SimpleNamespace(
        models=[
            model(
                "gemma4:12b",
                ModelSize(8000000000),
            ),
        ],
    )

    client.show.return_value = SimpleNamespace(
        capabilities=["completion"],
    )

    with mock_catalog(client):

        catalog = await OllamaModelCatalog(
            "http://localhost:11434"
        ).list_models()

    size = catalog.models[0].size_bytes

    assert size == 8000000000
    assert type(size) is int


@pytest.mark.asyncio
async def test_catalog_reports_thinking_controls():

    client = AsyncMock()

    client.list.return_value = SimpleNamespace(
        models=[
            model("gemma4:12b", 100),
            model("gpt-oss:20b", 200),
        ],
    )

    client.show.side_effect = [
        SimpleNamespace(
            capabilities=["completion", "thinking"],
            thinking={
                "values": [False, True],
                "default": True,
            },
        ),
        SimpleNamespace(
            capabilities=["completion", "thinking"],
            thinking={
                "values": ["low", "medium", "high"],
                "default": "medium",
            },
        ),
    ]

    with mock_catalog(client):

        catalog = await OllamaModelCatalog(
            "http://localhost:11434"
        ).list_models()

    gemma, oss = catalog.models

    assert gemma.thinking.values == (False, True)
    assert gemma.thinking.default is True

    assert oss.thinking.values == ("low", "medium", "high")
    assert oss.thinking.default == "medium"


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {},
        {"values": [], "default": False},
        {"values": [False, True], "default": 1},
        {"values": ["low"], "default": "high"},
        {"values": ["low", "low"], "default": "low"},
    ],
)
def test_invalid_thinking_metadata(metadata):

    from celeste.providers.catalog import _parse_thinking

    assert _parse_thinking(metadata) is None
