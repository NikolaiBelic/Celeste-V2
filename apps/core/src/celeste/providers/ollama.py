from ollama import AsyncClient

from celeste.providers.base import LLMProvider, Message


class OllamaProvider(LLMProvider):

    def __init__(
        self,
        model: str,
        *,
        host: str = "http://localhost:11434",
        think: bool = False,
        temperature: float = 0.7,
    ) -> None:
        self.model = model
        self.think = think
        self.temperature = temperature
        self._client = AsyncClient(host=host)

    async def chat(self, messages: list[Message]) -> str:
        response = await self._client.chat(
            model=self.model,
            messages=messages,
            think=self.think,
            options={
                "temperature": self.temperature,
            },
        )

        content = response.message.content

        if not content:
            raise RuntimeError("Ollama returned an empty response")

        return content