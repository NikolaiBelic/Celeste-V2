from typing import Any


class ExperimentIntegrityError(RuntimeError):
    pass


def require(condition: bool) -> None:

    if not condition:

        raise ExperimentIntegrityError(
            "Invalid experiment document"
        )


def is_string(value: Any) -> bool:

    return (
        isinstance(value, str)
        and bool(value.strip())
    )


def validate_experiment(
    document: Any,
    user_id: str,
    experiment_id: str,
) -> None:

    require(isinstance(document, dict))

    require(
        type(document.get("schema_version")) is int
        and document["schema_version"] == 1
    )

    require(document.get("user_id") == user_id)

    require(
        document.get("experiment_id") == experiment_id
    )

    require(
        is_string(document.get("saved_at"))
    )

    source = document.get("source")

    require(isinstance(source, dict))

    require(source.get("user_id") == user_id)

    identity = {
        "user_id": user_id,
        "run_id": source.get("run_id"),
        "turn_id": source.get("turn_id"),
        "call_id": source.get("call_id"),
    }

    require(
        all(
            is_string(value)
            for value in identity.values()
        )
    )

    request = source.get("request")

    require(isinstance(request, dict))

    require(
        request.get("event", "llm.request")
        == "llm.request"
    )

    for field in (
        "user_id",
        "run_id",
        "turn_id",
    ):

        if field in request:

            require(
                request[field] == identity[field]
            )

    payload = request.get("payload")

    require(isinstance(payload, dict))

    if "call_id" in payload:

        require(payload["call_id"] == identity["call_id"])

    for field in (
        "provider",
        "model",
        "purpose",
    ):

        require(
            is_string(payload.get(field))
        )

    messages = payload.get("messages", [])

    require(isinstance(messages, list))

    for message in messages:

        require(isinstance(message, dict))

        require(
            is_string(message.get("role"))
        )

        require(
            isinstance(message.get("content"), str)
        )

    terminal = source.get("terminal")

    if terminal is not None:

        require(isinstance(terminal, dict))

        if "event" in terminal:

            require(
                terminal["event"] in (
                    "llm.response",
                    "llm.error",
                    "llm.cancelled",
                )
            )

        for field in (
            "user_id",
            "run_id",
            "turn_id",
        ):

            if field in terminal:

                require(
                    terminal[field] == identity[field]
                )

        terminal_payload = terminal.get("payload")

        require(isinstance(terminal_payload, dict))

        if "call_id" in terminal_payload:

            require(
                terminal_payload["call_id"]
                == identity["call_id"]
            )

        for field in (
            "provider",
            "model",
            "purpose",
        ):

            if field in terminal_payload:

                require(
                    terminal_payload[field]
                    == payload[field]
                )

    results = document.get("results")

    require(
        isinstance(results, list)
        and bool(results)
    )

    for result in results:

        require(isinstance(result, dict))

        for field, value in identity.items():

            require(
                result.get(field) == value
            )

        require(
            result.get("purpose") == payload["purpose"]
        )

        require(
            is_string(result.get("provider"))
        )

        require(
            is_string(result.get("model"))
        )

        require(
            result.get("status") in (
                "completed",
                "failed",
            )
        )

        error_type = result.get("error_type")

        require(
            error_type is None
            or is_string(error_type)
        )

        if result["status"] == "completed":

            require(error_type is None)

        events = result.get("events")

        require(isinstance(events, list))

        for event in events:

            require(isinstance(event, dict))

            require(
                is_string(event.get("event"))
            )

            require(
                event.get("user_id", user_id)
                == user_id
            )

            event_payload = event.get("payload")

            require(
                isinstance(event_payload, dict)
            )

            require(
                event_payload.get("user_id", user_id)
                == user_id
            )

            for field in (
                "provider",
                "model",
                "purpose",
            ):

                if field in event_payload:

                    require(
                        event_payload[field]
                        == result[field]
                    )