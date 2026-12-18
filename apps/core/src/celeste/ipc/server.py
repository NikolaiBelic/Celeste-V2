import json
import sys

from typing import Any, TextIO


PROTOCOL_VERSION = 1


def _error(
    request_id: str | None,
    code: str,
    message: str,
) -> dict[str, Any]:

    return {
        "id": request_id,
        "error": {
            "code": code,
            "message": message,
        },
    }


def _result(
    request_id: str,
    result: dict[str, Any],
) -> dict[str, Any]:

    return {
        "id": request_id,
        "result": result,
    }


def _reject_json_constant(value: str) -> None:

    raise ValueError(f"Invalid JSON constant: {value}")


def handle_request(
    request: Any,
) -> tuple[dict[str, Any], bool]:

    if not isinstance(request, dict):
        return _error(
            None,
            "INVALID_REQUEST",
            "Request must be a JSON object",
        ), False

    request_id = request.get("id")

    if (
        not isinstance(request_id, str)
        or not request_id.strip()
    ):
        return _error(
            None,
            "INVALID_REQUEST",
            "Request id must be a non-empty string",
        ), False

    method = request.get("method")

    if (
        not isinstance(method, str)
        or not method.strip()
    ):
        return _error(
            request_id,
            "INVALID_REQUEST",
            "Method must be a non-empty string",
        ), False

    if request.keys() - {"id", "method", "params"}:
        return _error(
            request_id,
            "INVALID_REQUEST",
            "Request contains unknown fields",
        ), False

    params = request.get("params", {})

    if not isinstance(params, dict):
        return _error(
            request_id,
            "INVALID_PARAMS",
            "Params must be a JSON object",
        ), False

    if method not in (
        "system.health",
        "system.shutdown",
    ):
        return _error(
            request_id,
            "METHOD_NOT_FOUND",
            f"Unknown method: {method}",
        ), False

    if params:
        return _error(
            request_id,
            "INVALID_PARAMS",
            f"{method} does not accept parameters",
        ), False

    if method == "system.health":

        return _result(
            request_id,
            {
                "status": "ok",
                "protocol_version": PROTOCOL_VERSION,
            },
        ), False

    return _result(
        request_id,
        {
            "status": "shutting_down",
        },
    ), True


def serve(
    input_stream: TextIO,
    output_stream: TextIO,
) -> None:

    for line in input_stream:

        try:
            request = json.loads(
                line,
                parse_constant=_reject_json_constant,
            )

        except (ValueError, RecursionError):
            response = _error(
                None,
                "INVALID_JSON",
                "Invalid JSON request",
            )
            should_shutdown = False

        else:
            response, should_shutdown = (
                handle_request(request)
            )

        output_stream.write(
            json.dumps(
                response,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )

        output_stream.flush()

        if should_shutdown:
            break


def main() -> None:

    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    serve(
        input_stream=sys.stdin,
        output_stream=sys.stdout,
    )


if __name__ == "__main__":
    main()