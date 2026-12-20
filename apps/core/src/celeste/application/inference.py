from dataclasses import dataclass

from celeste.config.inference import (
    InferenceConfig,
    OllamaInferenceConfig,
    GeminiInferenceConfig,
)

from celeste.providers import (
    LLMProvider,
    create_provider,
)


@dataclass(frozen=True, slots=True)
class InferenceProviders:

    conversation: LLMProvider

    learning: LLMProvider


def build_inference_providers(
    config: InferenceConfig,
) -> InferenceProviders:

    if isinstance(config, OllamaInferenceConfig):

        shared_options = {
            "host": config.host,
            "think": config.think,
            "num_ctx": config.num_ctx,
            "keep_alive": config.keep_alive,
        }

        conversation = create_provider(
            config.provider,
            model=config.model,
            temperature=config.conversation_temperature,
            **shared_options,
        )

        learning = create_provider(
            config.provider,
            model=config.model,
            temperature=config.learning_temperature,
            num_predict=config.learning_num_predict,
            **shared_options,
        )

    elif isinstance(config, GeminiInferenceConfig):

        conversation = create_provider(
            config.provider,
            model=config.model,
            temperature=config.conversation_temperature,
        )

        learning = create_provider(
            config.provider,
            model=config.model,
            temperature=config.learning_temperature,
        )

    else:

        raise TypeError(
            "Unsupported inference configuration"
        )

    return InferenceProviders(
        conversation=conversation,
        learning=learning,
    )