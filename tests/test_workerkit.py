"""workerkit (the worker side) and workerproc (CORE's side) with a real worker process."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from chs_server import workerkit
from chs_server.workerproc import WorkerProcess, venv_python

FAKE = Path(__file__).resolve().parent / "fake_workers"


def run(coro):
    return asyncio.run(coro)


def test_parse_args():
    a = workerkit.parse_args(["--port", "5", "--mock", "--mock-delay", "0.5", "--x", "1"],
                             extra=[("--x", {"type": int})])
    assert (a.port, a.mock, a.mock_delay, a.x, a.parent_pid) == (5, True, 0.5, 1, 0)
    b = workerkit.parse_args([], extra=lambda p: p.add_argument("--model", default="m"))
    assert (b.port, b.mock, b.model) == (0, False, "m")
    assert workerkit.RECYCLE_EXIT == 75


def test_workerkit_is_stdlib_only():
    """Workers run in foreign environments: workerkit must import with nothing but the standard library."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import workerkit; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('chs_server', 'numpy', 'httpx', 'fastapi', 'pydantic')]; "
            "print(bad)")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(Path(workerkit.__file__).parent)],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0 and out.stdout.strip() == "[]", out.stderr


def test_venv_python(tmp_path):
    p = Path(venv_python(tmp_path / ".venv-x"))
    assert p.parent.parent == tmp_path / ".venv-x" and p.name.startswith("python")


def test_worker_round_trip():
    events: list[dict] = []
    exits: list[int | None] = []

    async def go():
        w = WorkerProcess("echo", python=sys.executable, script=FAKE / "echo_worker.py",
                          args=["--mock", "--greeting", "hey"], env={"ECHO_ENV": "set"},
                          on_event=events.append, on_exit=exits.append, start_timeout_s=30)
        await w.start()
        try:
            assert w.alive and w.port and w.pid
            assert events[0]["event"] == "listening" and events[0]["port"] == w.port and events[0]["name"] == "echo"
            status = await w.get("/status")
            assert status == {"state": "ready", "calls": 0, "mock": True, "env": "set"}
            r = await w.post("/echo", {"a": [1, 2]})
            assert r.status_code == 200 and r.json() == {"echo": {"a": [1, 2]}, "greeting": "hey"}
            assert (await w.get("/query?x=1"))["params"] == {"x": "1"}
            r = await w.post("/fail")
            assert r.status_code == 422 and r.json()["error"] == {"code": "bad_input", "message": "asked to fail"}
            r = await w.post("/boom")
            assert r.status_code == 500 and r.json()["error"]["code"] == "worker_error" and "kaboom" in r.json()["error"]["message"]
            r = await w.post("/nowhere")
            assert r.status_code == 404 and "/echo" in r.json()["error"]["message"]
            r = await w.post("/emit", {"n": 3})
            assert r.status_code == 202
            for _ in range(50):
                if any(e.get("event") == "custom" for e in events):
                    break
                await asyncio.sleep(0.02)
            assert {"event": "custom", "n": 3} in events
            # requests run on threads: a slow one doesn't block the others
            slow = asyncio.create_task(w.post("/slow", {"s": 0.6}))
            await asyncio.sleep(0.1)
            t0 = time.perf_counter()
            await w.get("/status")
            assert time.perf_counter() - t0 < 0.4
            assert (await slow).json() == {"slept": True}
            assert any("echo worker starting (mock=True" in line for line in w.tail)
            # without the token: refused
            req = urllib.request.Request(f"http://127.0.0.1:{w.port}/status")
            with pytest.raises(urllib.error.HTTPError) as e:
                await asyncio.to_thread(urllib.request.urlopen, req, None, 5)
            assert e.value.code == 401
        finally:
            await w.stop()
        assert not w.alive and w.returncode == 0
        await asyncio.sleep(0.1)
        assert exits == [0] and events[-1]["event"] == "exiting"

    run(go())


def test_worker_crash_and_recycle():
    async def go():
        exits: list[int | None] = []
        w = WorkerProcess("echo", python=sys.executable, script=FAKE / "echo_worker.py", args=[], on_exit=exits.append)
        await w.start()
        try:
            await w.post("/crash")
        except Exception:  # noqa: BLE001 - the connection drops
            pass
        for _ in range(100):
            if exits:
                break
            await asyncio.sleep(0.05)
        assert exits == [3] and not w.alive and not w.stopping
        assert "about to crash" in w.tail_text()
        await w.stop()

        exits.clear()
        events: list[dict] = []
        w = WorkerProcess("echo", python=sys.executable, script=FAKE / "echo_worker.py", args=[],
                          on_exit=exits.append, on_event=events.append)
        await w.start()
        assert (await w.post("/recycle")).json() == {"recycling": True}
        for _ in range(100):
            if exits:
                break
            await asyncio.sleep(0.05)
        assert exits == [workerkit.RECYCLE_EXIT]
        assert {"event": "recycling", "reason": "asked to"} in events
        await w.stop()

    run(go())


def test_start_failures(tmp_path):
    async def go():
        w = WorkerProcess("broken", python=sys.executable, script=FAKE / "broken_worker.py", args=[])
        with pytest.raises(RuntimeError) as e:
            await w.start()
        assert "exited with code 2 while starting" in str(e.value) and "No module named 'torch'" in str(e.value)

        w = WorkerProcess("silent", python=sys.executable, script=FAKE / "silent_worker.py", args=[], start_timeout_s=1)
        t0 = time.perf_counter()
        with pytest.raises(RuntimeError) as e:
            await w.start()
        assert "didn't start within 1 s" in str(e.value) and "thinking about it" in str(e.value)
        assert time.perf_counter() - t0 < 10 and not w.alive

        with pytest.raises(FileNotFoundError):
            await WorkerProcess("x", python=str(tmp_path / "nope" / "python"), script=FAKE / "echo_worker.py").start()
        with pytest.raises(FileNotFoundError):
            await WorkerProcess("x", python=sys.executable, script=tmp_path / "missing.py").start()

    run(go())


def test_worker_leaves_with_its_parent():
    """The worker exits by itself when the process named by --parent-pid ends."""
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.0)"])
    env = {**os.environ, "CORE_WORKER_TOKEN": "t"}
    worker = subprocess.Popen([sys.executable, "-u", str(FAKE / "echo_worker.py"), "--parent-pid", str(parent.pid)],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    try:
        first = worker.stdout.readline().decode()
        while not first.startswith(workerkit.EVENT_PREFIX):
            first = worker.stdout.readline().decode()
        assert json.loads(first[len(workerkit.EVENT_PREFIX):])["event"] == "listening"
        parent.wait()  # reaped, so its pid is really gone
        assert worker.wait(timeout=10) == 0
        assert b"has gone; shutting down" in worker.stdout.read()
    finally:
        if worker.poll() is None:
            worker.kill()


def _gone(pid: int) -> bool:
    """True once ``pid`` has exited (a zombie waiting for its new parent to reap it counts as gone)."""
    try:
        with open(f"/proc/{pid}/status") as f:
            return any(line.startswith("State:") and "Z" in line.split()[1] for line in f)
    except FileNotFoundError:
        return True


@pytest.mark.skipif(os.name == "nt" or not os.path.isdir("/proc"), reason="checks processes through /proc")
def test_exit_noticed_and_children_ended_when_a_child_holds_stdout():
    async def go():
        exits: list[int | None] = []
        w = WorkerProcess("echo", python=sys.executable, script=FAKE / "echo_worker.py", args=[], on_exit=exits.append)
        await w.start()
        child = (await w.post("/spawn")).json()["pid"]
        assert not _gone(child)
        try:
            await w.post("/crash")
        except Exception:  # noqa: BLE001 - the connection drops
            pass
        for _ in range(100):  # the child still has the pipe open: only waiting on the process notices
            if exits:
                break
            await asyncio.sleep(0.05)
        assert exits == [3]
        for _ in range(40):
            if _gone(child):
                break
            await asyncio.sleep(0.05)
        assert _gone(child), "the worker's child outlived it"
        await w.stop()

    run(go())


def test_worker_needs_a_token():
    env = {k: v for k, v in os.environ.items() if k != "CORE_WORKER_TOKEN"}
    out = subprocess.run([sys.executable, str(FAKE / "echo_worker.py")], capture_output=True, text=True, env=env, timeout=30)
    assert out.returncode == 2 and "CORE_WORKER_TOKEN" in out.stderr and "listening" not in out.stdout


def test_token_is_checked_before_the_body_is_read():
    async def go():
        w = WorkerProcess("echo", python=sys.executable, script=FAKE / "echo_worker.py", args=[])
        await w.start()
        try:
            def probe() -> bytes:
                with socket.create_connection(("127.0.0.1", w.port), timeout=5) as s:
                    # promises a large body it never sends: a worker that read first would hang here
                    s.sendall(b"POST /echo HTTP/1.1\r\nHost: x\r\nX-Worker-Token: wrong\r\nContent-Length: 1000000\r\n\r\n")
                    return s.recv(4096)

            reply = await asyncio.to_thread(probe)
            assert reply.startswith(b"HTTP/1.1 401") and b"bad worker token" in reply
            assert (await w.post("/echo", {"ok": 1})).status_code == 200
        finally:
            await w.stop()

    run(go())
