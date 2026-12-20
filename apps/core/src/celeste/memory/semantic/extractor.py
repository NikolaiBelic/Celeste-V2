from celeste.diagnostics.inference import inference_scope

from collections.abc import Sequence
from time import perf_counter

from celeste.diagnostics.context import emit_trace

from celeste.providers.base import LLMProvider
from celeste.memory.semantic.prompts import (
    EXTRACTION_INSTRUCTIONS,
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
            },
        )

        started = perf_counter()

        try:

            with inference_scope("semantic_learning"):
                raw = await self.provider.chat(messages)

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

        observation = raw.strip()

        if not observation:

            emit_trace(
                "learning.extraction.decision",
                {
                    "message_id": message["id"],
                    "outcome": "REJECTED",
                    "reason": "empty_response",
                    "observation": None,
                },
            )

            raise ValueError(
                "Empty semantic extraction response"
            )

        if observation.upper().rstrip(".") == "NADA":

            emit_trace(
                "learning.extraction.decision",
                {
                    "message_id": message["id"],
                    "outcome": "SKIPPED",
                    "reason": "no_information_token",
                    "observation": None,
                },
            )

            return None

        lines = observation.splitlines()

        if (
            len(lines) > 1
            and lines[0].strip().upper().rstrip(".") == "NADA"
        ):

            emit_trace(
                "learning.extraction.decision",
                {
                    "message_id": message["id"],
                    "outcome": "REJECTED",
                    "reason": "conflicting_response",
                    "observation": None,
                },
            )

            raise ValueError(
                "Conflicting semantic extraction response"
            )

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
