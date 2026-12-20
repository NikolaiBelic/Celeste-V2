

from ollama import AsyncClient

from celeste.diagnostics.inference import InferenceTrace

from celeste.diagnostics.metrics import (
    read_integer,
    read_text,
    milliseconds,
)


class OllamaEmbeddingProvider:

    def __init__(
        self,
        model: str = "bge-m3",
        host: str = "http://localhost:11434",
    ) -> None:

        self.model = model
        self.client = AsyncClient(host=host)

    async def embed(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not texts:
            return []

        call = InferenceTrace(
            category="embeddings",
            provider="ollama",
            model=self.model,
        )

        if call.enabled:

            call.request(
                {
                    "texts": texts,
                    "text_count": len(texts),
                },
            )

        with call.transport():

            response = await self.client.embed(
                model=self.model,
                input=texts,
            )

            vectors = response.embeddings


        if call.enabled:

            call.response(
                {
                    "response_model": read_text(
                        getattr(response, "model", None)
                    ),
                    "vectors": vectors,
                    "vector_count": len(vectors),
                    "dimensions": [
                        len(vector)
                        for vector in vectors
                    ],
                    "metrics": {
                        "prompt_tokens": read_integer(
                            getattr(
                                response,
                                "prompt_eval_count",
                                None,
                            )
                        ),
                        "total_duration_ms": milliseconds(
                            getattr(
                                response,
                                "total_duration",
                                None,
                            )
                        ),
                        "load_duration_ms": milliseconds(
                            getattr(
                                response,
                                "load_duration",
                                None,
                            )
                        ),
                    },
                },
            )

        return vectors
