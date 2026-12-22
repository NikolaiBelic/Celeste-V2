import json
from collections.abc import Sequence
from copy import deepcopy
from time import perf_counter

from celeste.diagnostics.context import emit_trace
from celeste.diagnostics.inference import inference_scope

from celeste.providers.base import LLMProvider
from celeste.memory.semantic.prompts import (
    EXTRACTION_INSTRUCTIONS,
    EXTRACTION_SCHEMA,
)


class SemanticExtractor:

    def __init__(
        self,
        provider: LLMProvider,
    ) -> None:

        self.provider = provider

    @staticmethod
    def _format_message(
        message: dict,
    ) -> str:

        role = message["role"]

        if role not in ("user", "assistant"):
            raise ValueError(
                "Invalid episodic message role"
            )

        role_name = (
            "Usuario"
            if role == "user"
            else "Asistente"
        )

        return (
            f"M{message['id']:03d} | "
            f"{message['created_at']} | "
            f"{role_name}: {message['content']}"
        )

    def build_prompt(
        self,
        message: dict,
        context: Sequence[dict] = (),
    ) -> str:

        if message["role"] != "user":
            raise ValueError(
                "Semantic extraction requires a user message"
            )

        if not message["content"].strip():
            raise ValueError(
                "User message cannot be empty"
            )

        previous_id = None

        for previous in context:

            if previous["id"] >= message["id"]:

                raise ValueError(
                    "Extraction context must precede "
                    "the source message"
                )

            if (
                previous_id is not None
                and previous["id"] <= previous_id
            ):

                raise ValueError(
                    "Extraction context must be chronological"
                )

            previous_id = previous["id"]

        formatted_context = "\n".join(
            self._format_message(previous)
            for previous in context
        )

        return (
            EXTRACTION_INSTRUCTIONS
            + "\n\nCONTEXTO ANTERIOR:\n"
            + (formatted_context or "(ninguno)")
            + "\n\nMENSAJE NUEVO:\n"
            + self._format_message(message)
        )

    async def extract(
        self,
        message: dict,
        context: Sequence[dict] = (),
    ) -> str | None:

        prompt = self.build_prompt(
            message,
            context,
        )

        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        emit_trace(
            "learning.extraction.started",
            {
                "message_id": message["id"],
                "context_message_ids": [
                    previous["id"]
                    for previous in context
                ],
                "messages": messages,
                "response_schema": EXTRACTION_SCHEMA,
            },
        )

        started = perf_counter()

        try:

            with inference_scope("semantic_learning"):
                raw = await self.provider.chat(
                    messages,
                    response_schema=deepcopy(EXTRACTION_SCHEMA),
                )

        except Exception as error:

            emit_trace(
                "learning.extraction.failed",
                {
                    "message_id": message["id"],
                    "reason": "provider_error",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "duration_ms": (
                        perf_counter() - started
                    ) * 1000,
                },
            )

            raise

        emit_trace(
            "learning.extraction.response",
            {
                "message_id": message["id"],
                "raw": (
                    raw
                    if isinstance(raw, str)
                    else None
                ),
                "response_type": type(raw).__name__,
                "duration_ms": (
                    perf_counter() - started
                ) * 1000,
            },
        )

        if not isinstance(raw, str):

            emit_trace(
                "learning.extraction.decision",
                {
                    "message_id": message["id"],
                    "outcome": "REJECTED",
                    "reason": "invalid_response_type",
                    "observation": None,
                },
            )

            raise ValueError(
                "Invalid semantic extraction response"
            )

        try:

            observation = self._parse_observation(raw)

        except ValueError as error:

            emit_trace(
                "learning.extraction.decision",
                {
                    "message_id": message["id"],
                    "outcome": "REJECTED",
                    "reason": "invalid_structured_response",
                    "observation": None,
                },
            )

            raise ValueError(
                "Invalid structured semantic extraction response"
            ) from error

        if observation is None:

            emit_trace(
                "learning.extraction.decision",
                {
                    "message_id": message["id"],
                    "outcome": "SKIPPED",
                    "reason": "null_observation",
                    "observation": None,
                },
            )

            return None

        emit_trace(
            "learning.extraction.decision",
            {
                "message_id": message["id"],
                "outcome": "ACCEPTED",
                "reason": "non_empty_observation",
                "observation": observation,
            },
        )

        return observation


    @staticmethod
    def _parse_observation(raw: str) -> str | None:

        def unique_object(pairs):

            result = {}

            for key, value in pairs:

                if key in result:
                    raise ValueError("Duplicate JSON property")

                result[key] = value

            return result

        document = json.loads(raw, object_pairs_hook=unique_object)

        if not isinstance(document, dict) or set(document) != {"observation"}:
            raise ValueError("Expected exactly one observation property")

        observation = document["observation"]

        if observation is None:
            return None

        if not isinstance(observation, str) or not observation.strip():
            raise ValueError("Expected a non-empty observation or null")

        observation = observation.strip()

        # The old sentinel is not a valid observation under this contract.
        if observation.splitlines()[0].strip().upper().rstrip(".") == "NADA":
            raise ValueError("Unexpected legacy sentinel")

        return observation
