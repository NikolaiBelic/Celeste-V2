from ollama import AsyncClient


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

        response = await self.client.embed(
            model=self.model,
            input=texts,
        )

        return response.embeddings