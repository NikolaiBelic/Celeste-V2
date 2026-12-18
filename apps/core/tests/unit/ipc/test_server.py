import json
import subprocess
import sys

from io import StringIO

import pytest

from celeste.ipc.server import (
    PROTOCOL_VERSION,
    serve,
)


def run_server(*requests):

    input_stream = StringIO(
        "".join(
            json.dumps(request) + "\n"
            for request in requests
        )
    )

    output_stream = StringIO()

    serve(input_stream, output_stream)

    return [
        json.loads(line)
        for line in output_stream.getvalue().splitlines()
    ]


def run_raw_server(content: str):

    output_stream = StringIO()

    serve(
        StringIO(content),
        output_stream,
    )

    return [
        json.loads(line)
        for line in output_stream.getvalue().splitlines()
    ]


def test_health_returns_protocol_status():

    responses = run_server(
        {
            "id": "1",
            "method": "system.health",
        }
    )

    assert responses == [
        {
            "id": "1",
            "result": {
                "status": "ok",
                "protocol_version": PROTOCOL_VERSION,
            },
        }
    ]


def test_shutdown_returns_acknowledgement_and_stops():

    responses = run_server(
        {
            "id": "1",
            "method": "system.shutdown",
        },
        {
            "id": "2",
            "method": "system.health",
        },
    )

    assert responses == [
        {
            "id": "1",
            "result": {
                "status": "shutting_down",
            },
        }
    ]


def test_empty_input_terminates_server():

    assert run_raw_server("") == []


@pytest.mark.parametrize(
    "content",
    [
        '{"invalid":\n',
        '{"id": "1", "params": NaN}\n',
    ],
)
def test_invalid_json_returns_error(content):

    response = run_raw_server(content)[0]

    assert response["id"] is None
    assert response["error"]["code"] == "INVALID_JSON"
    assert "result" not in response


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"method": "system.health"},
        {"id": 123, "method": "system.health"},
        {"id": "1"},
        {"id": "1", "method": ""},
        {
            "id": "1",
            "method": "system.health",
            "unknown": True,
        },
    ],
)
def test_invalid_request_returns_error(payload):

    response = run_server(payload)[0]

    assert response["error"]["code"] == (
        "INVALID_REQUEST"
    )
    assert "result" not in response


@pytest.mark.parametrize(
    "params",
    [
        [],
        {"unexpected": True},
    ],
)
def test_invalid_params_returns_error(params):

    response = run_server(
        {
            "id": "1",
            "method": "system.health",
            "params": params,
        }
    )[0]

    assert response["id"] == "1"
    assert response["error"]["code"] == (
        "INVALID_PARAMS"
    )


def test_unknown_method_does_not_stop_server():

    responses = run_server(
        {
            "id": "1",
            "method": "unknown.method",
        },
        {
            "id": "2",
            "method": "system.health",
            "params": {},
        },
    )

    assert len(responses) == 2

    assert responses[0]["id"] == "1"
    assert responses[0]["error"]["code"] == (
        "METHOD_NOT_FOUND"
    )

    assert responses[1]["id"] == "2"
    assert responses[1]["result"]["status"] == "ok"


def test_server_runs_as_subprocess():

    requests = [
        {
            "id": "petición-1",
            "method": "system.health",
        },
        {
            "id": "petición-2",
            "method": "system.shutdown",
        },
    ]

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "celeste.ipc.server",
        ],
        input="".join(
            json.dumps(
                request,
                ensure_ascii=False,
            ) + "\n"
            for request in requests
        ),
        capture_output=True,
        encoding="utf-8",
        timeout=10,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""

    responses = [
        json.loads(line)
        for line in completed.stdout.splitlines()
    ]

    assert len(responses) == 2

    assert responses[0]["id"] == "petición-1"
    assert responses[0]["result"]["status"] == "ok"

    assert responses[1]["id"] == "petición-2"
    assert responses[1]["result"]["status"] == (
        "shutting_down"
    )