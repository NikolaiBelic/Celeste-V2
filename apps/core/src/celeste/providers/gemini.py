import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from celeste.providers.base import LLMProvider, Message


class GeminiProvider(LLMProvider):

    def __init__(
        self,
        model: str = "gemini-3.5-flash",
        *,
        api_key: str | None = None,
        temperature: float = 0.7,
    ) -> None:
        self.model = model
        self.temperature = temperature

        load_dotenv()

        resolved_api_key = api_key or os.getenv("GEMINI_API_KEY")

        if not resolved_api_key:
            raise RuntimeError(
                "Gemini requires the GEMINI_API_KEY environment variable"
            )

        self._client = genai.Client(api_key=resolved_api_key)

    async def chat(self, messages: list[Message]) -> str:

        system_instructions = []
        contents = []

        for message in messages:

            if message["role"] == "system":
                system_instructions.append(message["content"])
                continue

            role = (
                "model"
                if message["role"] == "assistant"
                else "user"
            )

            contents.append(
                types.Content(
                    role=role,
                    parts=[
                        types.Part.from_text(
                            text=message["content"]
                        )
                    ],
                )
            )

        response = await self._client.aio.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "\n\n".join(system_instructions) or None
                ),
                temperature=self.temperature,
            ),
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response")

        return response.text