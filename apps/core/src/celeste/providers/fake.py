from copy import deepcopy
from typing import Any

from celeste.providers.base import LLMProvider, Message


class FakeLLMProvider(LLMProvider):

    def __init__(self, response: str = "Fake response") -> None:
        self.response = response
        self.last_messages: list[Message] = []
        self.last_response_schema: dict[str, Any] | None = None

    async def chat(
        self,
        messages: list[Message],
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        self.last_response_schema = deepcopy(response_schema)
        self.last_messages = [
            message.copy() for message in messages
        ]

        return self.response