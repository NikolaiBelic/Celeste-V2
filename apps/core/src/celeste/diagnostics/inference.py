import asyncio

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

from celeste.diagnostics.context import get_current_trace


_current_purpose: ContextVar[str | None] = ContextVar(
    "celeste_inference_purpose",
    default=None,
)


@contextmanager
def inference_scope(purpose: str) -> Iterator[None]:

    token = _current_purpose.set(purpose)

    try:
        yield

    finally:
        _current_purpose.reset(token)


class InferenceEventSink(Protocol):

    def emit(
        self,
        event: str,
        payload: dict[str, Any],
    ) -> object:
        ...


_current_inference_sink: ContextVar[
    InferenceEventSink | None
] = ContextVar(
    "celeste_current_inference_sink",
    default=None,
)


@contextmanager
def inference_capture_scope(
    sink: InferenceEventSink,
) -> Iterator[None]:

    if get_current_trace() is not None:

        raise RuntimeError(
            "Cannot capture an experiment inside a cognitive trace"
        )

    if _current_inference_sink.get() is not None:

        raise RuntimeError(
            "An inference capture is already active"
        )

    token = _current_inference_sink.set(sink)

    try:

        yield

    finally:

        _current_inference_sink.reset(token)


class InferenceTrace:

    def __init__(
        self,
        category: str,
        provider: str,
        model: str,
    ) -> None:

        capture = _current_inference_sink.get()

        self._trace = (
            capture
            if capture is not None
            else get_current_trace()
        )
        self._category = category
        self._duration_ms = None

        self._identity = {
            "call_id": (
                str(uuid4())
                if self._trace is not None
                else None
            ),
            "provider": provider,
            "model": model,
            "purpose": (
                _current_purpose.get()
                or (
                    "embedding"
                    if category == "embeddings"
                    else "unspecified"
                )
            ),
        }

    @property
    def enabled(self) -> bool:

        return self._trace is not None

    def _emit(
        self,
        event: str,
        payload: dict[str, Any],
    ) -> None:

        if self._trace is not None:

            self._trace.emit(
                f"{self._category}.{event}",
                {
                    **payload,
                    **self._identity,
                },
            )

    def request(
        self,
        payload: dict[str, Any],
    ) -> None:

        self._emit(
            "request",
            payload,
        )

    @contextmanager
    def transport(self) -> Iterator[None]:

        started = perf_counter()

        try:

            yield

        except asyncio.CancelledError:

            self._duration_ms = (
                perf_counter() - started
            ) * 1000

            self._emit(
                "cancelled",
                {
                    "duration_ms": self._duration_ms,
                },
            )

            raise

        except Exception as error:

            self._duration_ms = (
                perf_counter() - started
            ) * 1000

            self._emit(
                "error",
                {
                    "duration_ms": self._duration_ms,
                    "error_type": type(error).__name__,
                },
            )

            raise

        else:

            self._duration_ms = (
                perf_counter() - started
            ) * 1000

    def response(
        self,
        payload: dict[str, Any],
    ) -> None:

        self._emit(
            "response",
            {
                **payload,
                "duration_ms": self._duration_ms,
            },
        )
