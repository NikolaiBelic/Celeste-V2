import asyncio
import logging
import sys

from celeste.config.settings import Settings, load_settings

from celeste.diagnostics.logging import configure_logging

from celeste.application.runtime import create_runtime

from celeste.providers import create_provider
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

    provider = create_provider(
        "ollama",
        model="gemma4:12b",
        think=False,
        temperature=0.7,
        num_ctx=8192,
        keep_alive="10m",
    )

    learning_provider = create_provider(
        "ollama",
        model="gemma4:12b",
        think=False,
        temperature=0,
        num_ctx=8192,
        num_predict=2048,
        keep_alive="10m",
    )

    embeddings = OllamaEmbeddingProvider(
        model="bge-m3",
    )

    runtime = create_runtime(
        settings,
        provider,
        embeddings,
        learning_provider=learning_provider,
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