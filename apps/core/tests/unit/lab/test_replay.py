from unittest.mock import AsyncMock, Mock

from uuid import uuid4

import pytest

from celeste.config.settings import Settings

from celeste.providers.catalog import (
    InstalledModel,
    ModelCatalog,
)

from celeste.diagnostics.inference import InferenceTrace

from celeste.lab.source import (
    ReplaySource,
    InvalidReplaySourceError,
)

from celeste.lab.replay import (
    ReplayRunner,
    ReplayUnavailableError,
    prepare_ollama_request,
)


@pytest.fixture
def source():

    return ReplaySource(
        user_id=str(uuid4()),
        run_id=str(uuid4()),
        turn_id=str(uuid4()),
        call_id=str(uuid4()),
        request={
            "payload": {
                "provider": "ollama",
                "model": "gemma4:12b",
                "purpose": "semantic_learning",
                "think": False,
                "keep_alive": "10m",
                "options": {
                    "temperature": 0.0,
                    "num_ctx": 8192,
                    "num_predict": 2048,
                },
                "messages": [
                    {
                        "role": "system",
                        "content": "Extract useful observations.",
                    },
                    {
                        "role": "user",
                        "content": "Mi perra se llama Kenya.",
                    },
                ],
            },
        },
        terminal=None,
    )


@pytest.fixture
def settings(tmp_path):

    return Settings(
        environment="dev",
        data_dir=tmp_path / "dev",
    )


@pytest.fixture
def dependencies(monkeypatch):

    catalog = Mock()

    catalog.list_models = AsyncMock(
        return_value=ModelCatalog(
            provider="ollama",
            host="http://localhost:11434",
            models=(
                InstalledModel(
                    name="gemma4:12b",
                    size_bytes=None,
                    parameter_size=None,
                    quantization=None,
                    capabilities=("completion",),
                    selectable=True,
                ),
                InstalledModel(
                    name="qwen3.5:9b",
                    size_bytes=None,
                    parameter_size=None,
                    quantization=None,
                    capabilities=("completion",),
                    selectable=True,
                ),
                InstalledModel(
                    name="bge-m3:latest",
                    size_bytes=None,
                    parameter_size=None,
                    quantization=None,
                    capabilities=("embedding",),
                    selectable=False,
                ),
            ),
        )
    )

    provider = Mock()
    provider.close = AsyncMock()

    async def chat(messages, *, response_schema=None):

        call = InferenceTrace(
            category="llm",
            provider="ollama",
            model="qwen3.5:9b",
        )

        call.request(
            {"messages": messages, **({"format": response_schema} if response_schema is not None else {})}
        )

        with call.transport():
            pass

        call.response(
            {
                "content": "Observation",
                "outcome": "accepted",
            }
        )

        return "Observation"

    provider.chat = AsyncMock(
        side_effect=chat
    )

    factory = Mock(
        return_value=provider
    )

    monkeypatch.setattr(
        "celeste.lab.replay.OllamaModelCatalog",
        Mock(return_value=catalog),
    )

    monkeypatch.setattr(
        "celeste.lab.replay.create_provider",
        factory,
    )

    return catalog, provider, factory


def test_prepares_original_request(source):

    messages, options = prepare_ollama_request(
        source
    )

    assert messages == source.request["payload"]["messages"]

    assert options == {
        "temperature": 0.0,
        "think": False,
        "keep_alive": 0,
        "num_ctx": 8192,
        "num_predict": 2048,
    }

    assert (
        source.request["payload"]["keep_alive"]
        == "10m"
    )

    messages[0]["content"] = "Modified"

    assert (
        source.request["payload"]["messages"][0]["content"]
        == "Extract useful observations."
    )


def test_preserves_missing_optional_parameters(source):

    options = source.request["payload"]["options"]

    del options["num_predict"]
    del options["num_ctx"]

    _, prepared = prepare_ollama_request(
        source
    )

    assert "num_predict" not in prepared
    assert "num_ctx" not in prepared


def test_rejects_remote_source(source):

    source.request["payload"]["provider"] = "gemini"

    with pytest.raises(InvalidReplaySourceError):

        prepare_ollama_request(source)


def test_rejects_unsupported_options(source):

    source.request["payload"]["options"]["seed"] = 42

    with pytest.raises(InvalidReplaySourceError):

        prepare_ollama_request(source)


@pytest.mark.parametrize(
    "temperature",
    [
        True,
        -1,
        float("nan"),
        float("inf"),
        "0.7",
    ],
)
def test_rejects_invalid_temperature(
    source,
    temperature,
):

    source.request["payload"]["options"][
        "temperature"
    ] = temperature

    with pytest.raises(InvalidReplaySourceError):

        prepare_ollama_request(source)


def test_rejects_unsupported_message(source):

    source.request["payload"]["messages"][0][
        "role"
    ] = "tool"

    with pytest.raises(InvalidReplaySourceError):

        prepare_ollama_request(source)


def test_rejects_prod(tmp_path):

    settings = Settings(
        environment="prod",
        data_dir=tmp_path / "prod",
    )

    with pytest.raises(ReplayUnavailableError):

        ReplayRunner(settings)

    assert not settings.data_dir.exists()


@pytest.mark.asyncio
async def test_replays_with_another_model(
    settings,
    source,
    dependencies,
):

    _, provider, factory = dependencies

    runner = ReplayRunner(settings)

    result = await runner.run(
        source,
        model="qwen3.5:9b",
    )

    assert result.status == "completed"
    assert result.error_type is None
    assert result.model == "qwen3.5:9b"
    assert result.call_id == source.call_id

    factory.assert_called_once_with(
        "ollama",
        model="qwen3.5:9b",
        host="http://localhost:11434",
        local_transport=True,
        temperature=0.0,
        think=False,
        keep_alive=0,
        num_ctx=8192,
        num_predict=2048,
    )

    provider.chat.assert_awaited_once_with(
        source.request["payload"]["messages"]
    )

    provider.close.assert_awaited_once()

    assert len(result.events) == 2

    assert (
        result.events[0]["payload"]["purpose"]
        == "semantic_learning"
    )

    assert not settings.data_dir.exists()


@pytest.mark.asyncio
async def test_defaults_to_original_model(
    settings,
    source,
    dependencies,
):

    _, _, factory = dependencies

    result = await ReplayRunner(settings).run(source)

    assert result.model == source.model

    assert (
        factory.call_args.kwargs["model"]
        == source.model
    )


@pytest.mark.parametrize(
    "model",
    [
        "missing-model",
        "bge-m3:latest",
        "remote-model:cloud",
    ],
)
@pytest.mark.asyncio
async def test_rejects_unselectable_model(
    settings,
    source,
    dependencies,
    model,
):

    _, provider, factory = dependencies

    with pytest.raises(ReplayUnavailableError):

        await ReplayRunner(settings).run(
            source,
            model=model,
        )

    factory.assert_not_called()
    provider.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_inference_is_captured(
    settings,
    source,
    dependencies,
):

    _, provider, _ = dependencies

    async def failed_chat(messages):

        call = InferenceTrace(
            category="llm",
            provider="ollama",
            model="gemma4:12b",
        )

        call.request(
            {"messages": messages}
        )

        with call.transport():

            raise RuntimeError("Failed")

    provider.chat.side_effect = failed_chat

    result = await ReplayRunner(settings).run(source)

    assert result.status == "failed"
    assert result.error_type == "RuntimeError"

    assert result.events[-1]["event"] == "llm.error"

    provider.close.assert_awaited_once()


@pytest.mark.parametrize(
    "think",
    [False, True, None, "low", "medium", "high"],
)
def test_preserves_recorded_thinking(source, think):

    source.request["payload"]["think"] = think

    _, options = prepare_ollama_request(source)

    assert options["think"] == think


@pytest.mark.parametrize("think", [0, 1, "", "unknown", []])
def test_rejects_invalid_recorded_thinking(source, think):

    source.request["payload"]["think"] = think

    with pytest.raises(InvalidReplaySourceError):

        prepare_ollama_request(source)


def test_replay_preserves_supported_thinking():

    from celeste.providers.catalog import ThinkingCapabilities
    from celeste.lab.replay import resolve_replay_thinking

    boolean = ThinkingCapabilities(
        values=(False, True),
        default=True,
    )

    levels = ThinkingCapabilities(
        values=("low", "medium", "high"),
        default="medium",
    )

    with pytest.raises(ReplayUnavailableError):
        resolve_replay_thinking(False, levels)

    with pytest.raises(ReplayUnavailableError):
        resolve_replay_thinking("high", boolean)
    assert resolve_replay_thinking("high", levels) == "high"
    assert resolve_replay_thinking(False, boolean) is False
    assert resolve_replay_thinking(None, levels) is None



@pytest.mark.asyncio
async def test_explicit_thinking_override(
    settings,
    source,
    dependencies,
):

    from dataclasses import replace
    from celeste.providers.catalog import ThinkingCapabilities

    catalog, _, factory = dependencies

    original = catalog.list_models.return_value

    model = replace(
        original.models[1],
        thinking=ThinkingCapabilities(
            values=(False, True),
            default=True,
        ),
    )

    catalog.list_models.return_value = replace(
        original,
        models=(model,),
    )

    source.request["payload"]["think"] = "low"

    result = await ReplayRunner(settings).run(
        source,
        model=model.name,
        think_override=False,
    )

    assert result.status == "completed"

    assert factory.call_args.kwargs["think"] is False
    assert source.request["payload"]["think"] == "low"

    factory.reset_mock()

    with pytest.raises(ReplayUnavailableError):

        await ReplayRunner(settings).run(
            source,
            model=model.name,
            think_override="high",
        )

    factory.assert_not_called()


@pytest.mark.asyncio
async def test_explicit_model_default(
    settings,
    source,
    dependencies,
):

    _, _, factory = dependencies

    result = await ReplayRunner(settings).run(
        source,
        model="qwen3.5:9b",
        think_override=None,
    )

    assert result.status == "completed"
    assert factory.call_args.kwargs["think"] is None



def test_prepares_structured_request(source):

    schema = {"type": "object", "properties": {"observation": {"type": ["string", "null"]}}}
    source.request["payload"]["format"] = schema

    _, options = prepare_ollama_request(source)

    assert options["response_schema"] == schema
    assert options["response_schema"] is not schema
    assert options["response_schema"]["properties"] is not schema["properties"]


@pytest.mark.parametrize("value", [None, "json", [], {}, 1])
def test_rejects_unsupported_response_schema(source, value):

    source.request["payload"]["format"] = value

    with pytest.raises(InvalidReplaySourceError, match="response schema"):

        prepare_ollama_request(source)


@pytest.mark.asyncio
async def test_replays_structured_request(source, settings, dependencies):

    _, provider, factory = dependencies
    schema = {"type": "object", "properties": {"observation": {"type": ["string", "null"]}}}
    source.request["payload"]["format"] = schema

    result = await ReplayRunner(settings).run(source)

    assert result.status == "completed"
    provider.chat.assert_awaited_once_with(
        source.request["payload"]["messages"],
        response_schema=schema,
    )
    assert "response_schema" not in factory.call_args.kwargs
    request = next(event for event in result.events if event["event"] == "llm.request")
    assert request["payload"]["format"] == schema
