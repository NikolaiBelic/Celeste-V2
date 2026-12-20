import json
import subprocess
import sys

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from celeste.diagnostics.tracing import TRACE_FILENAME


WORKER_CODE = """
import sys
import time

from pathlib import Path

from celeste.diagnostics.tracing import TraceRecorder


directory = Path(sys.argv[1])
user_id = sys.argv[2]
worker = int(sys.argv[3])

recorder = TraceRecorder(
    directory,
    max_segment_bytes=1024,
)

trace = recorder.start_turn(user_id)

(directory / f"worker-{worker}.ready").touch()

deadline = time.monotonic() + 10

while not (
    directory / f"worker-{1 - worker}.ready"
).exists():

    if time.monotonic() >= deadline:
        raise TimeoutError("Worker unavailable")

    time.sleep(0.01)

for number in range(16):

    assert trace.emit(
        "test.concurrent",
        {
            "worker": worker,
            "number": number,
        },
    )

    time.sleep(0.01)

assert recorder.failed_events == 0
"""


def test_independent_processes_share_trace_storage(
    tmp_path,
):

    user_id = str(uuid4())

    def run_worker(worker):

        return subprocess.run(
            [
                sys.executable,
                "-c",
                WORKER_CODE,
                str(tmp_path),
                user_id,
                str(worker),
            ],
            capture_output=True,
            encoding="utf-8",
            timeout=30,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:

        results = list(
            executor.map(
                run_worker,
                range(2),
            )
        )

    for result in results:

        assert result.returncode == 0, result.stderr

    directory = tmp_path / user_id

    archives = sorted(
        directory.glob("cognitive.*.jsonl")
    )

    assert archives

    files = [
        *archives,
        directory / TRACE_FILENAME,
    ]

    events = [
        json.loads(line)
        for path in files
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert len(events) == 32

    assert {
        event["user_id"]
        for event in events
    } == {user_id}

    assert len({
        event["run_id"]
        for event in events
    }) == 2

    assert len({
        event["turn_id"]
        for event in events
    }) == 2

    for worker in range(2):

        worker_events = [
            event
            for event in events
            if event["payload"]["worker"] == worker
        ]

        assert [
            event["payload"]["number"]
            for event in worker_events
        ] == list(range(16))

        assert [
            event["sequence"]
            for event in worker_events
        ] == list(range(1, 17))