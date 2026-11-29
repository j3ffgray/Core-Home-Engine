"""A tiny worker for tests/test_workerkit.py, built on workerkit the way real workers are."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "chs_server"))

from workerkit import WorkerApp, WorkerError, parse_args  # noqa: E402

args = parse_args(extra=lambda p: p.add_argument("--greeting", default="hello"))
app = WorkerApp("echo")
state = {"calls": 0}
app.status_fn = lambda: {"state": "ready", "calls": state["calls"], "mock": args.mock, "env": os.environ.get("ECHO_ENV")}


@app.route("POST", "/echo")
def echo(body):
    state["calls"] += 1
    return {"echo": body, "greeting": args.greeting}


@app.route("GET", "/query")
def query(params):
    return {"params": params}


@app.route("POST", "/emit")
def send_event(body):
    app.emit({"event": "custom", "n": body.get("n")})
    return 202, {"sent": True}


@app.route("POST", "/slow")
def slow(body):
    time.sleep(float(body.get("s", 0.5)))
    return {"slept": True}


@app.route("POST", "/fail")
def fail(body):
    raise WorkerError("asked to fail", code="bad_input", status=422)


@app.route("POST", "/boom")
def boom(body):
    raise RuntimeError("kaboom")


@app.route("POST", "/recycle")
def recycle(body):
    app.recycle("asked to")
    return {"recycling": True}


@app.route("POST", "/spawn")
def spawn(body):
    """Start a child that keeps the worker's stdout open and outlives it (like a stray compiler process)."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    return {"pid": child.pid}


@app.route("POST", "/crash")
def crash(body):
    print("about to crash: error in the GPU", flush=True)
    os._exit(3)


print(f"echo worker starting (mock={args.mock}, delay={args.mock_delay})", flush=True)
app.serve(args.port, args.parent_pid)
