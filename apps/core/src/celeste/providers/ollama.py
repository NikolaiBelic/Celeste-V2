
import logging

from ollama import AsyncClient

from .base import LLMProvider, Message


logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):

    def __init__(
        self,
        model: str,
        *,
        host: str = "http://localhost:11434",
        think: bool = False,
        temperature: float = 0.7,
        num_ctx: int | None = None,
    ) -> None:
        self.model = model
        self.think = think
        self.temperature = temperature
        self.num_ctx = num_ctx
        self._client = AsyncClient(host=host)

    async def chat(self, messages: list[Message]) -> str:
        options = {
            "temperature": self.temperature,
        }

        if self.num_ctx is not None:
            options["num_ctx"] = self.num_ctx

        response = await self._client.chat(
            model=self.model,
            messages=messages,
            think=self.think,
            options=options,
        )

        content = response.message.content

        if not content:
            thinking = getattr(
                response.message,
                "thinking",
                None,
            )

            logger.error(
                "Ollama returned an empty response: "
                "model=%s, done_reason=%s, "
                "prompt_tokens=%s, generated_tokens=%s, "
                "thinking_characters=%s",
                self.model,
                getattr(response, "done_reason", None),
                getattr(response, "prompt_eval_count", None),
                getattr(response, "eval_count", None),
                len(thinking or ""),
            )

            raise RuntimeError(
                "Ollama returned an empty response"
            )

        return content
