import os
import re

from typing import Any


REDACTED = "[REDACTED]"

SECRET_ENVIRONMENT_SUFFIXES = (
    "_API_KEY",
    "_ACCESS_TOKEN",
    "_AUTH_TOKEN",
    "_CLIENT_SECRET",
)

SENSITIVE_FIELDS = frozenset({
    "api_key",
    "apikey",
    "authorization",
    "access_token",
    "refresh_token",
    "client_secret",
    "password",
})

BEARER_PATTERN = re.compile(
    r"(?i)\bBearer[ \t]+[^\s,;]+"
)


def configured_secrets() -> tuple[str, ...]:

    secrets = {
        value
        for name, value in os.environ.items()
        if (
            name.upper().endswith(
                SECRET_ENVIRONMENT_SUFFIXES
            )
            and len(value) >= 8
        )
    }

    return tuple(
        sorted(
            secrets,
            key=len,
            reverse=True,
        )
    )


def redact_text(
    text: str,
    *,
    secrets: tuple[str, ...] | None = None,
) -> str:

    if secrets is None:

        secrets = configured_secrets()

    for secret in secrets:

        text = text.replace(
            secret,
            REDACTED,
        )

    return text


def redact_log_text(
    text: str,
) -> str:

    text = redact_text(text)

    return BEARER_PATTERN.sub(
        f"Bearer {REDACTED}",
        text,
    )


def redact_payload(
    payload: Any,
) -> Any:

    secrets = configured_secrets()

    def visit(value):

        if isinstance(value, str):

            return redact_text(
                value,
                secrets=secrets,
            )

        if isinstance(value, dict):

            return {
                key: (
                    REDACTED
                    if (
                        isinstance(key, str)
                        and key.casefold() in SENSITIVE_FIELDS
                    )
                    else visit(item)
                )
                for key, item in value.items()
            }

        if isinstance(value, list):

            return [
                visit(item)
                for item in value
            ]

        if isinstance(value, tuple):

            return tuple(
                visit(item)
                for item in value
            )

        return value

    return visit(payload)