import asyncio
import logging
import sys

from celeste.config.settings import Settings, load_settings

from celeste.diagnostics.logging import configure_logging

from celeste.application.runtime import create_runtime
from celeste.lab.comparison import ComparisonService

from celeste.application.inference_settings import (
    InferenceSettingsService,
)

from celeste.config.inference_store import (
    InferenceConfigStore,
)

from celeste.application.inference import build_inference_providers
from celeste.embeddings.ollama import OllamaEmbeddingProvider

from celeste.ipc.application import create_application_server
from celeste.ipc.server import IpcServer, serve_async


def create_desktop_server(
    settings: Settings,
) -> IpcServer:

    if not settings.is_dev:
        raise RuntimeError(
            "Desktop integration is currently available only in DEV"
        )

    inference_settings = InferenceSettingsService(
        active=settings.inference,
        store=InferenceConfigStore(
            settings.inference_path
        ),
    )

    providers = build_inference_providers(
        settings.inference
    )

    embeddings = OllamaEmbeddingProvider(
        model="bge-m3",
    )

    runtime = create_runtime(
        settings,
        providers.conversation,
        embeddings,
        learning_provider=providers.learning,
        inference_settings=inference_settings,
        comparison_service=ComparisonService(settings),
    )

    return create_application_server(runtime)


async def run_desktop() -> None:

    settings = load_settings()

    configure_logging(settings)

    logger = logging.getLogger("celeste.ipc.desktop")

    logger.info(
        "Desktop core starting | Environment=%s | "
        "Cognitive tracing=%s",
        settings.environment,
        settings.trace_enabled,
    )

    try:

        server = create_desktop_server(settings)

        logger.info("Desktop IPC server ready")

        await serve_async(
            sys.stdin,
            sys.stdout,
            server,
        )

    except Exception:

        logger.exception(
            "Desktop core execution failed"
        )

        raise

    finally:

        logger.info("Desktop core stopped")



def main() -> None:

    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    asyncio.run(run_desktop())


if __name__ == "__main__":
    main()
