from abc import ABC, abstractmethod
from typing import Literal, TypedDict


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMProvider(ABC):

    @abstractmethod
    async def chat(self, messages: list[Message]) -> str:
        raise NotImplementedError