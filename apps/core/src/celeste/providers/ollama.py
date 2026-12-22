import logging
from typing import Any


from ollama import AsyncClient

from celeste.config.inference import (
    ThinkingControl,
    validate_thinking,
)

from celeste.diagnostics.inference import InferenceTrace

from celeste.diagnostics.metrics import (
    read_integer as _read_integer,
    read_text as _read_text,
    milliseconds as _milliseconds,
    tokens_per_second as _tokens_per_second,
)

from .base import LLMProvider, Message


logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):

    def __init__(
        self,
        model: str,
        *,
        host: str = "http://localhost:11434",
        think: ThinkingControl = False,
        temperature: float = 0.7,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        keep_alive: str | int | None = None,
        local_transport: bool = False,
    ) -> None:

        self.model = model
        validate_thinking(think)

        self.think = think
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.keep_alive = keep_alive

        transport_options = (
            {
                "trust_env": False,
                "follow_redirects": False,
            }
            if local_transport
            else {}
        )

        self._client = AsyncClient(
            host=host,
            **transport_options,
        )

    async def close(self) -> None:

        await self._client.close()

    def _response_metrics(self, response) -> dict:

        prompt_tokens = _read_integer(
            getattr(
                response,
                "prompt_eval_count",
                None,
            )
        )

        generated_tokens = _read_integer(
            getattr(
                response,
                "eval_count",
                None,
            )
        )

        prompt_duration = _milliseconds(
            getattr(
                response,
                "prompt_eval_duration",
                None,
            )
        )

        generation_duration = _milliseconds(
            getattr(
                response,
                "eval_duration",
                None,
            )
        )

        return {
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "cached_prompt_tokens": _read_integer(
                getattr(
                    response,
                    "prompt_eval_cached_count",
                    None,
                )
            ),
            "total_duration_ms": _milliseconds(
                getattr(
                    response,
                    "total_duration",
                    None,
                )
            ),
            "load_duration_ms": _milliseconds(
                getattr(
                    response,
                    "load_duration",
                    None,
                )
            ),
            "prompt_duration_ms": prompt_duration,
            "generation_duration_ms": generation_duration,
            "generation_tokens_per_second": (
                _tokens_per_second(
                    generated_tokens,
                    generation_duration,
                )
            ),
        }

    async def chat(
        self,
        messages: list[Message],
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> str:

        options = {
            "temperature": self.temperature,
        }

        if self.num_ctx is not None:

            options["num_ctx"] = self.num_ctx

        if self.num_predict is not None:

            options["num_predict"] = self.num_predict

        request = {
            "model": self.model,
            "messages": messages,
            "think": self.think,
            "options": options,
        }

        if self.keep_alive is not None:

            request["keep_alive"] = self.keep_alive

        if response_schema is not None:

            request["format"] = response_schema

        call = InferenceTrace(
            category="llm",
            provider="ollama",
            model=self.model,
        )

        if call.enabled:

            call.request(
                {
                    "messages": messages,
                    "think": self.think,
                    "options": options,
                    "keep_alive": self.keep_alive,
                    **({"format": response_schema} if response_schema is not None else {}),
                },
            )

        with call.transport():

            response = await self._client.chat(
                **request
            )


        done_reason = getattr(
            response,
            "done_reason",
            None,
        )

        if call.enabled:

            content = _read_text(
                getattr(
                    response.message,
                    "content",
                    None,
                )
            )

            thinking = _read_text(
                getattr(
                    response.message,
                    "thinking",
                    None,
                )
            )

            if done_reason == "length":

                outcome = "truncated"

            elif not content or not content.strip():

                outcome = "empty"

            else:

                outcome = "accepted"

            call.response(
                {
                    "response_model": _read_text(
                        getattr(
                            response,
                            "model",
                            None,
                        )
                    ),
                    "content": content,
                    "thinking": thinking,
                    "done_reason": _read_text(
                        done_reason
                    ),
                    "outcome": outcome,
                    "metrics": self._response_metrics(
                        response
                    ),
                },
            )

        if done_reason == "length":

            logger.error(
                "Ollama response was truncated: "
                "model=%s, prompt_tokens=%s, "
                "generated_tokens=%s",
                self.model,
                getattr(
                    response,
                    "prompt_eval_count",
                    None,
                ),
                getattr(
                    response,
                    "eval_count",
                    None,
                ),
            )

            raise RuntimeError(
                "Ollama response was truncated"
            )

        content = response.message.content

        if not content or not content.strip():

            thinking = getattr(
                response.message,
                "thinking",
                None,
            )

            logger.error(
                "Ollama returned an empty response: "
                "model=%s, done_reason=%s, "
                "prompt_tokens=%s, generated_tokens=%s, "
                "thinking_characters=%s",
                self.model,
                done_reason,
                getattr(
                    response,
                    "prompt_eval_count",
                    None,
                ),
                getattr(
                    response,
                    "eval_count",
                    None,
                ),
                len(thinking or ""),
            )

            raise RuntimeError(
                "Ollama returned an empty response"
            )

        return content
