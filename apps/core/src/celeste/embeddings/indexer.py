import asyncio

from time import perf_counter

from celeste.diagnostics.context import (
    get_current_trace,
    get_user_trace,
    trace_scope,
)

from celeste.embeddings.ollama import OllamaEmbeddingProvider


class EmbeddingIndexerBase:

    def __init__(
        self,
        embeddings: OllamaEmbeddingProvider,
        repository,
    ) -> None:

        self.embeddings = embeddings
        self.repository = repository

    async def _index(
        self,
        item_id: int,
        content: str,
    ) -> None:

        trace = get_current_trace()

        if trace is not None:

            trace = get_user_trace(
                self.repository.database.user_id
            )

        with trace_scope(trace):

            await self._index_item(
                item_id,
                content,
            )

    async def _index_item(
        self,
        item_id: int,
        content: str,
    ) -> None:

        trace = get_current_trace()

        identity = {
            "item_id": item_id,
            "model": self.embeddings.model,
            "repository": type(self.repository).__name__,
        }

        started = perf_counter()
        phase = "lookup"

        try:

            existing = self.repository.get(
                item_id,
                self.embeddings.model,
            )

            if trace is not None:

                trace.emit(
                    "embeddings.index.checked",
                    {
                        **identity,
                        "existing": existing is not None,
                    },
                )

            if existing is not None:

                if trace is not None:

                    trace.emit(
                        "embeddings.index.reused",
                        {
                            **identity,
                            "dimensions": len(existing),
                        },
                    )

                return

            phase = "generation"

            vectors = await self.embeddings.embed(
                [content]
            )

            phase = "validation"

            if len(vectors) != 1:

                raise RuntimeError(
                    "Unexpected number of embeddings"
                )

            phase = "persistence"

            self.repository.save(
                item_id,
                self.embeddings.model,
                vectors[0],
            )

        except asyncio.CancelledError:

            if trace is not None:

                trace.emit(
                    "embeddings.index.cancelled",
                    {
                        **identity,
                        "phase": phase,
                        "duration_ms": (
                            perf_counter() - started
                        ) * 1000,
                    },
                )

            raise

        except Exception as error:

            if trace is not None:

                trace.emit(
                    "embeddings.index.failed",
                    {
                        **identity,
                        "phase": phase,
                        "error_type": type(error).__name__,
                        "duration_ms": (
                            perf_counter() - started
                        ) * 1000,
                    },
                )

            raise

        if trace is not None:

            trace.emit(
                "embeddings.index.completed",
                {
                    **identity,
                    "dimensions": len(vectors[0]),
                    "duration_ms": (
                        perf_counter() - started
                    ) * 1000,
                },
            )