from collections.abc import Sequence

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

        raw = await self.provider.chat([
            {
                "role": "user",
                "content": prompt,
            }
        ])

        if not isinstance(raw, str):
            raise ValueError(
                "Invalid semantic extraction response"
            )

        observation = raw.strip()

        if not observation:
            raise ValueError(
                "Empty semantic extraction response"
            )

        if observation.upper().rstrip(".") == "NADA":
            return None

        lines = observation.splitlines()

        if (
            len(lines) > 1
            and lines[0].strip().upper().rstrip(".") == "NADA"
        ):

            raise ValueError(
                "Conflicting semantic extraction response"
            )

        return observation