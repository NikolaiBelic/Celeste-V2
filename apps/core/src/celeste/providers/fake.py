from celeste.providers.base import LLMProvider, Message


class FakeLLMProvider(LLMProvider):

    def __init__(self, response: str = "Fake response") -> None:
        self.response = response
        self.last_messages: list[Message] = []

    async def chat(self, messages: list[Message]) -> str:
        self.last_messages = [
            message.copy() for message in messages
        ]

        return self.response