import os
from typing import Any


from dotenv import load_dotenv
from google import genai
from google.genai import types

from celeste.diagnostics.inference import InferenceTrace

from celeste.diagnostics.metrics import read_integer

from celeste.providers.base import LLMProvider, Message


def _serialize_metadata(value) -> dict | None:

    if value is None:
        return None

    try:

        result = value.model_dump(
            mode="json",
            exclude_none=True,
        )

        if isinstance(result, dict):
            return result

    except Exception:

        # Diagnostics must not interrupt inference.

        return None

    return None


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

        resolved_api_key = (
            api_key or os.getenv("GEMINI_API_KEY")
        )

        if not resolved_api_key:

            raise RuntimeError(
                "Gemini requires the GEMINI_API_KEY environment variable"
            )

        self._client = genai.Client(
            api_key=resolved_api_key
        )

    @staticmethod
    def _response_metrics(response) -> dict:

        usage = getattr(
            response,
            "usage_metadata",
            None,
        )

        return {
            "prompt_tokens": read_integer(
                getattr(
                    usage,
                    "prompt_token_count",
                    None,
                )
            ),
            "generated_tokens": read_integer(
                getattr(
                    usage,
                    "candidates_token_count",
                    None,
                )
            ),
            "cached_prompt_tokens": read_integer(
                getattr(
                    usage,
                    "cached_content_token_count",
                    None,
                )
            ),
            "thinking_tokens": read_integer(
                getattr(
                    usage,
                    "thoughts_token_count",
                    None,
                )
            ),
            "total_tokens": read_integer(
                getattr(
                    usage,
                    "total_token_count",
                    None,
                )
            ),
        }

    async def chat(
        self,
        messages: list[Message],
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> str:

        system_instructions = []
        contents = []

        for message in messages:

            if message["role"] == "system":

                system_instructions.append(
                    message["content"]
                )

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

        system_instruction = (
            "\n\n".join(system_instructions) or None
        )

        structured_options = {}

        if response_schema is not None:

            structured_options = {
                "response_mime_type": "application/json",
                "response_json_schema": response_schema,
            }

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self.temperature,
            **structured_options,
        )

        call = InferenceTrace(
            category="llm",
            provider="gemini",
            model=self.model,
        )

        if call.enabled:

            call.request(
                {
                    "messages": messages,
                    "system_instruction": system_instruction,
                    "contents": [
                        _serialize_metadata(content)
                        for content in contents
                    ],
                    "options": {
                        "temperature": self.temperature,
                        **structured_options,
                    },
                },
            )

        with call.transport():

            response = (
                await self._client.aio.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
            )

            content = response.text


        if call.enabled:

            candidates = getattr(
                response,
                "candidates",
                None,
            )

            if not isinstance(
                candidates,
                (list, tuple),
            ):
                candidates = []

            finish_reason = (
                getattr(
                    candidates[0],
                    "finish_reason",
                    None,
                )
                if candidates
                else None
            )

            call.response(
                {
                    "content": content,
                    "outcome": (
                        "accepted"
                        if content
                        else "empty"
                    ),
                    "done_reason": (
                        str(finish_reason)
                        if finish_reason is not None
                        else None
                    ),
                    "metrics": self._response_metrics(
                        response
                    ),
                    "usage_metadata": _serialize_metadata(
                        getattr(
                            response,
                            "usage_metadata",
                            None,
                        )
                    ),
                    "candidates": [
                        _serialize_metadata(candidate)
                        for candidate in candidates
                    ],
                    "prompt_feedback": _serialize_metadata(
                        getattr(
                            response,
                            "prompt_feedback",
                            None,
                        )
                    ),
                },
            )

        if not content:

            raise RuntimeError(
                "Gemini returned an empty response"
            )

        return content
