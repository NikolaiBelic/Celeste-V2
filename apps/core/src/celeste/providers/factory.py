from typing import Any

from celeste.providers.base import LLMProvider


DEFAULT_MODELS = {
    "ollama": "qwen3.5:9b",
    "gemini": "gemini-3.5-flash",
}


def create_provider(
    provider: str = "ollama",
    *,
    model: str | None = None,
    **options: Any,
) -> LLMProvider:

    provider = provider.strip().lower()

    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unknown provider: {provider!r}")

    selected_model = model or DEFAULT_MODELS[provider]

    if provider == "ollama":
        from celeste.providers.ollama import OllamaProvider

        return OllamaProvider(
            model=selected_model,
            **options,
        )

    if provider == "gemini":
        from celeste.providers.gemini import GeminiProvider

        return GeminiProvider(
            model=selected_model,
            **options,
        )