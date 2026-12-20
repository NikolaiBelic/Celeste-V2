import asyncio
import logging

from time import perf_counter
from uuid import uuid4

from ollama import AsyncClient

from celeste.diagnostics.context import get_current_trace

from .base import LLMProvider, Message


logger = logging.getLogger(__name__)


def _read_integer(value) -> int | None:

    if type(value) is int and value >= 0:

        return value

    return None


def _read_text(value) -> str | None:

    if isinstance(value, str):

        return value

    return None


def _milliseconds(value) -> float | None:

    duration = _read_integer(value)

    if duration is None:

        return None

    return duration / 1_000_000


def _tokens_per_second(
    tokens: int | None,
    duration_ms: float | None,
) -> float | None:

    if (
        tokens is None
        or duration_ms is None
        or duration_ms <= 0
    ):

        return None

    return tokens * 1000 / duration_ms


class OllamaProvider(LLMProvider):

    def __init__(
        self,
        model: str,
        *,
        host: str = "http://localhost:11434",
        think: bool = False,
        temperature: float = 0.7,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        keep_alive: str | int | None = None,
    ) -> None:

        self.model = model
        self.think = think
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.keep_alive = keep_alive

        self._client = AsyncClient(host=host)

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

        trace = get_current_trace()

        call_id = (
            str(uuid4())
            if trace is not None
            else None
        )

        if trace is not None:

            trace.emit(
                "llm.request",
                {
                    "call_id": call_id,
                    "provider": "ollama",
                    "model": self.model,
                    "messages": messages,
                    "think": self.think,
                    "options": options,
                    "keep_alive": self.keep_alive,
                },
            )

        started = perf_counter()

        try:

            response = await self._client.chat(
                **request
            )

        except asyncio.CancelledError:

            if trace is not None:

                trace.emit(
                    "llm.cancelled",
                    {
                        "call_id": call_id,
                        "provider": "ollama",
                        "model": self.model,
                        "duration_ms": (
                            perf_counter() - started
                        ) * 1000,
                    },
                )

            raise

        except Exception as error:

            if trace is not None:

                trace.emit(
                    "llm.error",
                    {
                        "call_id": call_id,
                        "provider": "ollama",
                        "model": self.model,
                        "error_type": type(error).__name__,
                        "duration_ms": (
                            perf_counter() - started
                        ) * 1000,
                    },
                )

            raise

        duration_ms = (
            perf_counter() - started
        ) * 1000

        done_reason = getattr(
            response,
            "done_reason",
            None,
        )

        if trace is not None:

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

            trace.emit(
                "llm.response",
                {
                    "call_id": call_id,
                    "provider": "ollama",
                    "model": self.model,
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
                    "duration_ms": duration_ms,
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