from unittest.mock import patch

import pytest

from celeste.config.settings import Settings

from celeste.config.inference import (
    OllamaInferenceConfig,
    GeminiInferenceConfig,
)

from celeste.application.inference import (
    build_inference_providers,
)


def test_default_configuration_preserves_desktop_model(
    tmp_path,
):

    settings = Settings(
        environment="dev",
        data_dir=tmp_path,
    )

    config = settings.inference

    assert isinstance(
        config,
        OllamaInferenceConfig,
    )

    assert config.model == "gemma4:12b"
    assert config.num_ctx == 8192
    assert config.think is False
    assert config.keep_alive == "10m"

    assert config.conversation_temperature == 0.7
    assert config.learning_temperature == 0.0
    assert config.learning_num_predict == 2048


def test_configuration_is_available_in_both_environments(
    tmp_path,
):

    dev = Settings(
        environment="dev",
        data_dir=tmp_path / "dev",
    )

    prod = Settings(
        environment="prod",
        data_dir=tmp_path / "prod",
    )

    assert dev.inference == prod.inference

    assert dev.inference is not prod.inference


@pytest.mark.parametrize(
    "options",
    [
        {"model": ""},
        {"model": " "},
        {"model": None},
        {"host": ""},
        {"think": 1},
        {"keep_alive": ""},
        {"num_ctx": 0},
        {"num_ctx": -1},
        {"num_ctx": True},
        {"learning_num_predict": 0},
        {"conversation_temperature": -0.1},
        {"conversation_temperature": float("nan")},
        {"conversation_temperature": float("inf")},
        {"learning_temperature": -1},
        {"learning_temperature": True},
    ],
)
def test_invalid_ollama_configuration(options):

    with pytest.raises(ValueError):

        OllamaInferenceConfig(**options)


@pytest.mark.parametrize(
    "options",
    [
        {"model": ""},
        {"conversation_temperature": -1},
        {"learning_temperature": float("nan")},
    ],
)
def test_invalid_gemini_configuration(options):

    arguments = {
        "model": "gemini-test",
        **options,
    }

    with pytest.raises(ValueError):

        GeminiInferenceConfig(**arguments)


def test_ollama_providers_share_model():

    config = OllamaInferenceConfig(
        model="custom-model",
        num_ctx=4096,
    )

    with patch(
        "celeste.application.inference.create_provider"
    ) as factory:

        conversation = object()
        learning = object()

        factory.side_effect = [
            conversation,
            learning,
        ]

        providers = build_inference_providers(
            config
        )

    assert providers.conversation is conversation
    assert providers.learning is learning

    assert factory.call_count == 2

    first, second = factory.call_args_list

    assert first.args == ("ollama",)
    assert second.args == ("ollama",)

    assert first.kwargs == {
        "model": "custom-model",
        "host": "http://localhost:11434",
        "think": False,
        "num_ctx": 4096,
        "keep_alive": "10m",
        "temperature": 0.7,
    }

    assert second.kwargs == {
        **first.kwargs,
        "temperature": 0.0,
        "num_predict": 2048,
    }


def test_gemini_providers_use_native_options():

    config = GeminiInferenceConfig(
        model="gemini-test",
    )

    with patch(
        "celeste.application.inference.create_provider"
    ) as factory:

        build_inference_providers(config)

    assert factory.call_count == 2

    first, second = factory.call_args_list

    assert first.args == ("gemini",)
    assert second.args == ("gemini",)

    assert first.kwargs == {
        "model": "gemini-test",
        "temperature": 0.7,
    }

    assert second.kwargs == {
        "model": "gemini-test",
        "temperature": 0.0,
    }


def test_unsupported_configuration_is_rejected():

    with pytest.raises(
        TypeError,
        match="Unsupported inference configuration",
    ):

        build_inference_providers(object())