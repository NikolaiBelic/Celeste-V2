import asyncio
import json

from io import StringIO
from queue import Queue
from threading import Event
from unittest.mock import AsyncMock

import pytest

from celeste.ipc.server import (
    IpcMethodError,
    IpcServer,
    serve_async,
)


def request_line(
    request_id,
    method,
    params=None,
):

    return json.dumps({
        "id": request_id,
        "method": method,
        "params": params or {},
    }) + "\n"


def read_responses(output):

    return [
        json.loads(line)
        for line in output.getvalue().splitlines()
    ]


@pytest.mark.asyncio
async def test_server_dispatches_async_method():

    handler = AsyncMock(
        return_value={"value": 42}
    )

    server = IpcServer(
        methods={
            "test.example": handler,
        }
    )

    output = StringIO()

    await serve_async(
        StringIO(
            request_line(
                "1",
                "test.example",
                {"number": 42},
            )
        ),
        output,
        server,
    )

    handler.assert_awaited_once_with(
        {"number": 42}
    )

    assert read_responses(output) == [
        {
            "id": "1",
            "result": {
                "value": 42,
            },
        }
    ]


@pytest.mark.asyncio
async def test_method_error_preserves_server():

    handler = AsyncMock(
        side_effect=IpcMethodError(
            "TEST_ERROR",
            "Expected failure",
        )
    )

    server = IpcServer(
        methods={
            "test.failure": handler,
        }
    )

    output = StringIO()

    await serve_async(
        StringIO(
            request_line("1", "test.failure")
            + request_line("2", "system.health")
        ),
        output,
        server,
    )

    responses = read_responses(output)

    assert responses[0]["error"] == {
        "code": "TEST_ERROR",
        "message": "Expected failure",
    }

    assert responses[1]["result"]["status"] == "ok"


@pytest.mark.asyncio
async def test_unexpected_error_preserves_server():

    handler = AsyncMock(
        side_effect=RuntimeError(
            "Internal private detail"
        )
    )

    server = IpcServer(
        methods={
            "test.failure": handler,
        }
    )

    output = StringIO()

    await serve_async(
        StringIO(
            request_line("1", "test.failure")
            + request_line("2", "system.health")
        ),
        output,
        server,
    )

    responses = read_responses(output)

    assert responses[0]["error"] == {
        "code": "INTERNAL_ERROR",
        "message": "IPC method execution failed",
    }

    assert responses[1]["result"]["status"] == "ok"

    assert "Internal private detail" not in (
        output.getvalue()
    )


@pytest.mark.asyncio
async def test_shutdown_waits_for_close_callback():

    output = StringIO()
    completed = []

    async def close():

        assert output.getvalue() == ""

        await asyncio.sleep(0)

        completed.append(True)

    server = IpcServer(
        on_close=close,
    )

    await serve_async(
        StringIO(
            request_line("1", "system.shutdown")
        ),
        output,
        server,
    )

    assert completed == [True]

    assert read_responses(output) == [
        {
            "id": "1",
            "result": {
                "status": "shutting_down",
            },
        }
    ]


@pytest.mark.asyncio
async def test_eof_invokes_close_callback():

    close = AsyncMock()

    server = IpcServer(
        on_close=close,
    )

    await serve_async(
        StringIO(""),
        StringIO(),
        server,
    )

    close.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_shutdown_can_be_retried():

    close = AsyncMock(
        side_effect=[
            RuntimeError("Close failed"),
            None,
        ]
    )

    server = IpcServer(
        on_close=close,
    )

    output = StringIO()

    await serve_async(
        StringIO(
            request_line("1", "system.shutdown")
            + request_line("2", "system.health")
            + request_line("3", "system.shutdown")
        ),
        output,
        server,
    )

    responses = read_responses(output)

    assert responses[0]["error"]["code"] == (
        "INTERNAL_ERROR"
    )

    assert responses[1]["result"]["status"] == "ok"

    assert responses[2]["result"]["status"] == (
        "shutting_down"
    )

    assert close.await_count == 2


class InteractiveInput:

    def __init__(self):

        self.lines = Queue()
        self.waiting = Event()
        self.read_count = 0

    def readline(self):

        self.read_count += 1

        if self.read_count == 2:
            self.waiting.set()

        return self.lines.get()


@pytest.mark.asyncio
async def test_background_task_progresses_while_waiting_for_input():

    input_stream = InteractiveInput()

    output_stream = StringIO()

    release = asyncio.Event()
    completed = asyncio.Event()

    tasks = []

    async def background_work():

        await release.wait()

        completed.set()

    async def handler(params):

        tasks.append(
            asyncio.create_task(
                background_work()
            )
        )

        return {"status": "started"}

    server = IpcServer(
        methods={
            "test.background": handler,
        }
    )

    input_stream.lines.put(
        request_line("1", "test.background")
    )

    serving = asyncio.create_task(
        serve_async(
            input_stream,
            output_stream,
            server,
        )
    )

    try:

        waiting = await asyncio.to_thread(
            input_stream.waiting.wait,
            2,
        )

        assert waiting

        assert not completed.is_set()

        assert read_responses(output_stream)[0][
            "result"
        ] == {
            "status": "started",
        }

        release.set()

        await asyncio.wait_for(
            completed.wait(),
            timeout=2,
        )

        assert not serving.done()

    finally:

        release.set()

        input_stream.lines.put("")

        await asyncio.wait_for(
            serving,
            timeout=2,
        )

        await asyncio.gather(*tasks)


def test_reserved_system_methods_cannot_be_overridden():

    with pytest.raises(
        ValueError,
        match="Cannot override reserved system methods",
    ):

        IpcServer(
            methods={
                "system.health": AsyncMock(),
            }
        )