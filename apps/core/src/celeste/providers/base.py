from abc import ABC, abstractmethod
from typing import Any, Literal, TypedDict


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMProvider(ABC):

    @abstractmethod
    async def chat(
        self,
        messages: list[Message],
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        raise NotImplementedError