from celeste.diagnostics.context import emit_trace

from celeste.embeddings.ollama import OllamaEmbeddingProvider


class QueryEmbedding:

    def __init__(
        self,
        provider: OllamaEmbeddingProvider,
        query: str,
    ) -> None:

        self.provider = provider
        self.query = query
        self.model = provider.model

        self._vector: list[float] | None = None

    async def resolve(
        self,
        provider: OllamaEmbeddingProvider,
        query: str,
    ) -> list[float]:

        if (
            provider is not self.provider
            or query != self.query
            or provider.model != self.model
        ):

            raise ValueError(
                "Query embedding does not match request"
            )

        if self._vector is None:

            vectors = await provider.embed([query])

            if len(vectors) != 1 or not vectors[0]:

                raise RuntimeError(
                    "Unexpected query embedding"
                )

            self._vector = vectors[0]

            emit_trace(
                "embeddings.query.created",
                {
                    "query": query,
                    "model": self.model,
                    "dimensions": len(self._vector),
                    "vector": self._vector,
                },
            )

        else:

            emit_trace(
                "embeddings.query.reused",
                {
                    "query": query,
                    "model": self.model,
                    "dimensions": len(self._vector),
                },
            )

        return self._vector
