import asyncio
import logging
import sys

from celeste.config.settings import Settings, load_settings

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

    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        datefmt="%H:%M:%S",
    )

    logging.getLogger("celeste").setLevel(
        settings.log_level
    )

    server = create_desktop_server(settings)

    await serve_async(
        sys.stdin,
        sys.stdout,
        server,
    )


def main() -> None:

    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    asyncio.run(run_desktop())


if __name__ == "__main__":
    main()