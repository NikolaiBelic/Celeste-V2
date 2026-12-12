from celeste.providers import LLMProvider, Message
from celeste.storage.conversations import ConversationRepository


class Celeste:

    def __init__(
        self,
        provider: LLMProvider,
        repository: ConversationRepository,
        conversation_id: int | None = None,
    ) -> None:
        self.provider = provider
        self.repository = repository

        self.conversation_id = (
            conversation_id
            if conversation_id is not None
            else repository.create()
        )

    async def respond(self, message: str) -> str:
        stored_messages = self.repository.get_messages(
            self.conversation_id
        )

        messages: list[Message] = [
            {
                "role": stored["role"],
                "content": stored["content"],
            }
            for stored in stored_messages
        ]

        messages.append({
            "role": "user",
            "content": message,
        })

        response = await self.provider.chat(messages)

        self.repository.add_message(
            self.conversation_id,
            "user",
            message,
        )

        self.repository.add_message(
            self.conversation_id,
            "assistant",
            response,
        )

        return response