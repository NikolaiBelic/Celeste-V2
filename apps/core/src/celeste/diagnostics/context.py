from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from celeste.diagnostics.tracing import TurnTrace


_current_trace: ContextVar[TurnTrace | None] = (
    ContextVar(
        "celeste_current_trace",
        default=None,
    )
)


def get_current_trace() -> TurnTrace | None:

    return _current_trace.get()


@contextmanager
def trace_scope(
    trace: TurnTrace | None,
) -> Iterator[None]:

    token = _current_trace.set(trace)

    try:

        yield

    finally:

        _current_trace.reset(token)


def emit_trace(
    event: str,
    payload: dict[str, Any],
) -> bool:

    trace = get_current_trace()

    if trace is None:

        return False

    return trace.emit(
        event,
        payload,
    )

def get_user_trace(
    user_id: str,
) -> TurnTrace | None:

    trace = get_current_trace()

    if (
        trace is None
        or trace.user_id != user_id
    ):

        return None

    return trace