import json

import pytest

from celeste.config.inference import (
    GeminiInferenceConfig,
    OllamaInferenceConfig,
)

from celeste.config.inference_store import (
    InferenceConfigStore,
)

from celeste.config.settings import load_settings


@pytest.fixture
def store(tmp_path):

    return InferenceConfigStore(
        tmp_path / "settings" / "inference.json"
    )


def test_missing_configuration_uses_defaults(
    store,
):

    config = store.load()

    assert config == OllamaInferenceConfig()

    assert not store.path.exists()


@pytest.mark.parametrize(
    "config",
    [
        OllamaInferenceConfig(),
        OllamaInferenceConfig(
            model="custom-model",
            num_ctx=16384,
            conversation_temperature=0.4,
            learning_temperature=0.1,
        ),
        GeminiInferenceConfig(
            model="custom-gemini-model",
        ),
    ],
)
def test_configuration_round_trip(
    store,
    config,
):

    store.save(config)

    assert store.load() == config


def test_configuration_contains_schema_version(
    store,
):

    store.save(OllamaInferenceConfig())

    payload = json.loads(
        store.path.read_text(encoding="utf-8")
    )

    assert payload["schema_version"] == 1
    assert payload["provider"] == "ollama"


def test_gemini_configuration_contains_no_api_key(
    store,
):

    store.save(
        GeminiInferenceConfig(
            model="custom-model",
        )
    )

    payload = json.loads(
        store.path.read_text(encoding="utf-8")
    )

    assert "api_key" not in payload


def test_rejects_host_credentials(store):

    config = OllamaInferenceConfig(
        host="http://user:password@localhost:11434"
    )

    with pytest.raises(ValueError):

        store.save(config)

    assert not store.path.exists()


@pytest.mark.parametrize(
    "version",
    [0, 2, True, "1", None],
)
def test_rejects_unsupported_versions(
    store,
    version,
):

    payload = store.serialize(
        OllamaInferenceConfig()
    )

    payload["schema_version"] = version

    with pytest.raises(ValueError):

        store.deserialize(payload)


def test_rejects_unknown_provider(store):

    payload = store.serialize(
        OllamaInferenceConfig()
    )

    payload["provider"] = "unknown"

    with pytest.raises(ValueError):

        store.deserialize(payload)


def test_rejects_unknown_fields(store):

    payload = store.serialize(
        OllamaInferenceConfig()
    )

    payload["unexpected"] = True

    with pytest.raises(ValueError):

        store.deserialize(payload)


def test_rejects_missing_fields(store):

    payload = store.serialize(
        OllamaInferenceConfig()
    )

    del payload["model"]

    with pytest.raises(ValueError):

        store.deserialize(payload)


def test_rejects_invalid_parameter_values(
    store,
):

    payload = store.serialize(
        OllamaInferenceConfig()
    )

    payload["num_ctx"] = -1

    with pytest.raises(ValueError):

        store.deserialize(payload)


@pytest.mark.parametrize(
    "content",
    [
        "{broken",
        "[]",
        "null",
        '{"provider":"ollama","provider":"gemini"}',
        '{"temperature":NaN}',
    ],
)
def test_invalid_file_is_preserved(
    store,
    content,
):

    store.path.parent.mkdir(
        parents=True
    )

    store.path.write_text(
        content,
        encoding="utf-8",
    )

    original = store.path.read_bytes()

    with pytest.raises(ValueError):

        store.load()

    assert store.path.read_bytes() == original


def test_save_replaces_previous_configuration(
    store,
):

    store.save(
        OllamaInferenceConfig()
    )

    updated = OllamaInferenceConfig(
        model="another-model",
    )

    store.save(updated)

    assert store.load() == updated

    assert list(store.path.parent.iterdir()) == [
        store.path
    ]


def test_failed_replacement_preserves_old_config(
    store,
    monkeypatch,
):

    original = OllamaInferenceConfig()

    store.save(original)

    def fail(*args, **kwargs):

        raise OSError("Replacement failed")

    monkeypatch.setattr(
        "celeste.config.inference_store.os.replace",
        fail,
    )

    with pytest.raises(OSError):

        store.save(
            OllamaInferenceConfig(
                model="another-model",
            )
        )

    assert store.load() == original

    assert list(store.path.parent.iterdir()) == [
        store.path
    ]


def test_settings_load_environment_configuration(
    monkeypatch,
    tmp_path,
):

    monkeypatch.setattr(
        "celeste.config.settings.load_dotenv",
        lambda *args, **kwargs: None,
    )

    monkeypatch.setenv(
        "CELESTE_DATA_DIR",
        str(tmp_path),
    )

    monkeypatch.setenv(
        "CELESTE_TRACE_ENABLED",
        "false",
    )

    monkeypatch.setenv(
        "CELESTE_ENV",
        "dev",
    )

    dev = load_settings()

    config = OllamaInferenceConfig(
        model="dev-model",
    )

    InferenceConfigStore(
        dev.inference_path
    ).save(config)

    assert load_settings().inference == config

    monkeypatch.setenv(
        "CELESTE_ENV",
        "prod",
    )

    prod = load_settings()

    assert prod.inference == (
        OllamaInferenceConfig()
    )

    assert dev.inference_path != prod.inference_path


@pytest.mark.parametrize(
    "think",
    [False, True, None, "low", "medium", "high"],
)
def test_thinking_configuration_round_trip(store, think):

    config = OllamaInferenceConfig(think=think)

    store.save(config)

    assert store.load() == config


@pytest.mark.parametrize(
    "think",
    [1, 0, "", "invalid", [], {}],
)
def test_rejects_invalid_thinking_configuration(think):

    with pytest.raises(ValueError):

        OllamaInferenceConfig(think=think)
