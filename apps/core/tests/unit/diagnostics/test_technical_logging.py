import json
import logging

from uuid import uuid4

import pytest

from celeste.diagnostics.logging import (
    SafeLogFormatter,
    TechnicalLogHandler,
)

from celeste.diagnostics.redaction import (
    redact_text,
    redact_log_text,
    redact_payload,
)

from celeste.diagnostics.tracing import TraceRecorder


def test_redacts_configured_api_key(monkeypatch):

    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "private-test-api-key",
    )

    result = redact_text(
        "API key: private-test-api-key"
    )

    assert result == "API key: [REDACTED]"


def test_redacts_bearer_token():

    result = redact_log_text(
        "Authorization: Bearer abcdef123456"
    )

    assert result == (
        "Authorization: Bearer [REDACTED]"
    )


def test_redacts_nested_payload(monkeypatch):

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "private-test-openai-key",
    )

    payload = {
        "messages": [
            {
                "content": (
                    "Token: private-test-openai-key"
                ),
            }
        ],
        "api_key": "another-key",
        "score": 0.75,
    }

    result = redact_payload(payload)

    assert result["messages"][0]["content"] == (
        "Token: [REDACTED]"
    )

    assert result["api_key"] == "[REDACTED]"

    assert result["score"] == 0.75

    assert payload["api_key"] == "another-key"


def test_ordinary_content_is_preserved():

    payload = {
        "message": "Mi perra se llama Kenya.",
        "vectors": [
            [0.1, 0.2, 0.3],
        ],
        "score": 0.95,
    }

    assert redact_payload(payload) == payload


def test_technical_log_appends_between_handlers(tmp_path):

    path = tmp_path / "celeste.log"

    first = TechnicalLogHandler(path)

    second = TechnicalLogHandler(path)

    try:

        first.emit(
            logging.LogRecord(
                name="celeste.test",
                level=logging.INFO,
                pathname=__file__,
                lineno=1,
                msg="First execution",
                args=(),
                exc_info=None,
            )
        )

        second.emit(
            logging.LogRecord(
                name="celeste.test",
                level=logging.INFO,
                pathname=__file__,
                lineno=1,
                msg="Second execution",
                args=(),
                exc_info=None,
            )
        )

    finally:

        first.close()
        second.close()

    assert path.read_text(
        encoding="utf-8"
    ).splitlines() == [
        "First execution",
        "Second execution",
    ]


def test_technical_log_redacts_credentials(
    tmp_path,
    monkeypatch,
):

    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "private-test-api-key",
    )

    path = tmp_path / "celeste.log"

    handler = TechnicalLogHandler(path)

    handler.setFormatter(
        SafeLogFormatter("%(message)s")
    )

    try:

        handler.emit(
            logging.LogRecord(
                name="celeste.test",
                level=logging.ERROR,
                pathname=__file__,
                lineno=1,
                msg="Request failed: %s",
                args=("private-test-api-key",),
                exc_info=None,
            )
        )

    finally:

        handler.close()

    content = path.read_text(
        encoding="utf-8"
    )

    assert "private-test-api-key" not in content

    assert "[REDACTED]" in content


def test_formatter_redacts_exception_details(monkeypatch):

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "private-test-openai-key",
    )

    try:

        raise RuntimeError(
            "private-test-openai-key"
        )

    except RuntimeError as error:

        record = logging.LogRecord(
            name="celeste.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Failed",
            args=(),
            exc_info=(
                type(error),
                error,
                error.__traceback__,
            ),
        )

    formatter = SafeLogFormatter(
        "%(message)s"
    )

    result = formatter.format(record)

    assert "RuntimeError" in result

    assert "private-test-openai-key" not in result

    assert "[REDACTED]" in result


def test_technical_log_failure_does_not_raise(
    tmp_path,
    capsys,
):

    parent = tmp_path / "not-a-directory"

    parent.write_text(
        "test",
        encoding="utf-8",
    )

    handler = TechnicalLogHandler(
        parent / "celeste.log"
    )

    try:

        handler.emit(
            logging.LogRecord(
                name="celeste.test",
                level=logging.ERROR,
                pathname=__file__,
                lineno=1,
                msg="Original diagnostic content",
                args=(),
                exc_info=None,
            )
        )

    finally:

        handler.close()

    captured = capsys.readouterr()

    assert "Technical log write failed" in (
        captured.err
    )

    assert "Original diagnostic content" not in (
        captured.err
    )


def test_trace_recorder_redacts_configured_secrets(
    tmp_path,
    monkeypatch,
):

    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "private-test-api-key",
    )

    user_id = str(uuid4())

    recorder = TraceRecorder(
        tmp_path
    )

    trace = recorder.start_turn(user_id)

    original = {
        "content": "private-test-api-key",
        "ordinary": "Kenya",
    }

    assert trace.emit(
        "test.event",
        original,
    )

    path = (
        tmp_path
        / user_id
        / "cognitive.jsonl"
    )

    record = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert record["payload"]["content"] == (
        "[REDACTED]"
    )

    assert record["payload"]["ordinary"] == "Kenya"

    assert original["content"] == (
        "private-test-api-key"
    )