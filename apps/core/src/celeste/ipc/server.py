import asyncio
import json
import logging
import sys

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TextIO


logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1

MethodHandler = Callable[
    [dict[str, Any]],
    Awaitable[dict[str, Any]],
]

CloseHandler = Callable[
    [],
    Awaitable[None],
]


class IpcMethodError(Exception):

    def __init__(
        self,
        code: str,
        message: str,
    ) -> None:

        super().__init__(message)

        self.code = code
        self.message = message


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


class IpcServer:

    def __init__(
        self,
        methods: Mapping[str, MethodHandler] | None = None,
        on_close: CloseHandler | None = None,
    ) -> None:

        self._methods = dict(methods or {})

        if self._methods.keys() & {
            "system.health",
            "system.shutdown",
        }:
            raise ValueError(
                "Cannot override reserved system methods"
            )

        self._on_close = on_close
        self._closed = False

    async def close(self) -> None:

        if self._closed:
            return

        if self._on_close is not None:

            await self._on_close()

        self._closed = True

    async def handle_request(
        self,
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

        if self._closed:
            return _error(
                request_id,
                "SERVER_CLOSED",
                "IPC server is closed",
            ), False

        try:

            if method in (
                "system.health",
                "system.shutdown",
            ):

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

                await self.close()

                return _result(
                    request_id,
                    {
                        "status": "shutting_down",
                    },
                ), True

            handler = self._methods.get(method)

            if handler is None:

                return _error(
                    request_id,
                    "METHOD_NOT_FOUND",
                    f"Unknown method: {method}",
                ), False

            result = await handler(params)

            if not isinstance(result, dict):

                raise TypeError(
                    "IPC method must return a JSON object"
                )

            return _result(
                request_id,
                result,
            ), False

        except IpcMethodError as error:

            return _error(
                request_id,
                error.code,
                error.message,
            ), False

        except Exception:

            logger.exception(
                "IPC method execution failed | Method=%s",
                method,
            )

            return _error(
                request_id,
                "INTERNAL_ERROR",
                "IPC method execution failed",
            ), False


async def serve_async(
    input_stream: TextIO,
    output_stream: TextIO,
    server: IpcServer | None = None,
) -> None:

    if server is None:
        server = IpcServer()

    try:

        while True:

            line = await asyncio.to_thread(
                input_stream.readline
            )

            if line == "":
                break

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
                    await server.handle_request(request)
                )

            try:

                encoded = json.dumps(
                    response,
                    ensure_ascii=True,
                    allow_nan=False,
                )

            except (TypeError, ValueError, RecursionError):

                logger.exception(
                    "IPC response serialization failed"
                )

                encoded = json.dumps(
                    _error(
                        response.get("id"),
                        "INTERNAL_ERROR",
                        "Response cannot be serialized",
                    )
                )

            output_stream.write(encoded + "\n")
            output_stream.flush()

            if should_shutdown:
                break

    finally:

        await server.close()


def serve(
    input_stream: TextIO,
    output_stream: TextIO,
    server: IpcServer | None = None,
) -> None:

    asyncio.run(
        serve_async(
            input_stream,
            output_stream,
            server,
        )
    )


def main() -> None:

    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
    )

    serve(
        input_stream=sys.stdin,
        output_stream=sys.stdout,
    )


if __name__ == "__main__":
    main()