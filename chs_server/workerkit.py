"""The worker side of a CORE worker process. Standard library only.

A service whose model needs its own Python environment (another PyTorch, compiled extensions)
runs a small worker script in that environment, and CORE talks to it over HTTP on 127.0.0.1.
The script imports this file as a top-level module, so it must not import ``chs_server`` or any
third-party package::

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the chs_server folder
    from workerkit import WorkerApp, WorkerError, parse_args

    args = parse_args(extra=lambda p: p.add_argument("--model", default="..."))
    app = WorkerApp("kimodo")

    @app.route("POST", "/run")
    def run(body):
        ...
        return {"ok": True}          # or (status, {...}); raise WorkerError for a clean failure

    app.serve(args.port, args.parent_pid)

The protocol (what ``chs_server.workerproc.WorkerProcess`` expects):

* every request must carry ``X-Worker-Token`` equal to the ``CORE_WORKER_TOKEN`` environment variable
  (a worker without one refuses to start);
* stdout lines starting with ``@@core `` are JSON events for CORE; the first is
  ``{"event": "listening", "port": N}``; every other line goes to CORE's log;
* ``GET /status`` answers ``status_fn()``; ``POST /shutdown`` exits;
* the worker exits when CORE's process (``--parent-pid``) goes away, however it ended;
* exit code ``RECYCLE_EXIT`` (75) means "start me again" (e.g. after a CUDA error), not a crash.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict
from urllib.parse import parse_qsl, urlsplit

PROTOCOL = 1
EVENT_PREFIX = "@@core "
RECYCLE_EXIT = 75  # "restart me": the process state can't be trusted (e.g. after a CUDA error)
TOKEN_ENV = "CORE_WORKER_TOKEN"

_print_lock = threading.Lock()


def parse_args(argv: list[str] | None = None, extra: Any = None) -> argparse.Namespace:
    """The standard worker arguments (``--port --parent-pid --mock --mock-delay``) plus your own.

    ``extra`` is a function that adds arguments to the parser, or a list of
    ``(flags, kwargs)`` pairs such as ``[("--model", {"default": "x"})]``.
    """
    p = argparse.ArgumentParser(description="CORE worker")
    p.add_argument("--port", type=int, default=0, help="0 = any free port (reported in the 'listening' event)")
    p.add_argument("--parent-pid", type=int, default=0, help="exit when this process (CORE) ends; 0 = don't watch")
    p.add_argument("--mock", action="store_true", help="no model: fake results, for tests and UI work")
    p.add_argument("--mock-delay", type=float, default=1.0, help="seconds a mock load or job takes")
    if callable(extra):
        extra(p)
    elif extra:
        for flags, kwargs in extra:
            p.add_argument(*([flags] if isinstance(flags, str) else flags), **(kwargs or {}))
    return p.parse_args(argv)


def emit(event: dict[str, Any] | str, **data: Any) -> None:
    """Send an event line to CORE: ``emit({"event": "state", "state": "ready"})`` or ``emit("state", state="ready")``."""
    payload = {"event": event, **data} if isinstance(event, str) else {**event, **data}
    line = EVENT_PREFIX + json.dumps(payload, default=str)
    with _print_lock:
        print(line, flush=True)


class WorkerError(Exception):
    """A clean failure: the handler's caller gets ``status`` and ``{"error": {"code", "message"}}``."""

    def __init__(self, message: str, code: str = "job_failed", status: int = 500) -> None:
        super().__init__(message)
        self.message, self.code, self.status = message, code, status


Handler = Callable[[Dict[str, Any]], Any]


class WorkerApp:
    """A tiny JSON-over-HTTP server for one worker. Handlers take the JSON body (for GET: the
    query parameters) and return a dict, or ``(status, dict)``."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.routes: dict[tuple[str, str], Handler] = {}
        self.started = time.time()
        self.status_fn: Callable[[], dict[str, Any]] = self.default_status
        self.server: ThreadingHTTPServer | None = None
        self.exit_code = 0
        self.stopping = threading.Event()

    # -- the API for worker scripts --------------------------------------------------

    def route(self, method: str, path: str) -> Callable[[Handler], Handler]:
        def register(fn: Handler) -> Handler:
            self.routes[(method.upper(), path)] = fn
            return fn

        return register

    emit = staticmethod(emit)

    def default_status(self) -> dict[str, Any]:
        return {"name": self.name, "state": "ready", "pid": os.getpid(), "uptime_s": round(time.time() - self.started, 1)}

    def shutdown(self, code: int = 0) -> None:
        """Stop serving (from any thread); ``serve`` then exits with ``code``."""
        self.exit_code = code
        self.stopping.set()
        if self.server is not None:
            threading.Thread(target=self.server.shutdown, daemon=True).start()

    def recycle(self, reason: str) -> None:
        """Ask CORE for a fresh process: exits with ``RECYCLE_EXIT`` after the current reply is sent."""
        emit("recycling", reason=reason)
        threading.Timer(0.3, self.shutdown, args=(RECYCLE_EXIT,)).start()

    def serve(self, port: int = 0, parent_pid: int | None = None, *, hard_exit: bool = True) -> int:
        """Serve until ``/shutdown``, ``shutdown()`` or CORE going away. With ``hard_exit`` (the default)
        the process then leaves at once with ``os._exit``, without waiting for library threads
        (the OS frees everything it held, GPU memory included); otherwise the exit code is returned."""
        try:
            sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
        token = os.environ.get(TOKEN_ENV, "")
        if not token:
            print(f"[{self.name}] refusing to serve: {TOKEN_ENV} isn't set (CORE sets it when it starts a worker)",
                  file=sys.stderr, flush=True)
            raise SystemExit(2)
        server = ThreadingHTTPServer(("127.0.0.1", int(port or 0)), _make_handler(self, token))
        server.daemon_threads = True
        self.server = server
        emit("listening", port=server.server_address[1], pid=os.getpid(), name=self.name, protocol=PROTOCOL)
        if parent_pid:
            threading.Thread(target=watch_parent, args=(self, int(parent_pid)), name="parent", daemon=True).start()
        try:
            server.serve_forever(poll_interval=0.25)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        emit("exiting", code=self.exit_code)
        sys.stdout.flush()
        if hard_exit:
            os._exit(self.exit_code)
        return self.exit_code

    # -- requests -----------------------------------------------------------------

    def dispatch(self, method: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/status" and ("GET", "/status") not in self.routes:
            return 200, self.status_fn()
        if method == "POST" and path == "/shutdown":
            self.shutdown(0)
            return 200, {"shutting_down": True}
        handler = self.routes.get((method, path))
        if handler is None:
            known = sorted({p for _, p in self.routes} | {"/status", "/shutdown"})
            return 404, {"error": {"code": "not_found", "message": f"{method} {path}; this worker has {', '.join(known)}"}}
        try:
            result = handler(body)
        except WorkerError as exc:
            return exc.status, {"error": {"code": exc.code, "message": exc.message}}
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return 500, {"error": {"code": "worker_error", "message": f"{type(exc).__name__}: {exc}"}}
        if isinstance(result, tuple):
            status, payload = result
            return int(status), payload if payload is not None else {}
        return 200, result if result is not None else {}


def _make_handler(app: WorkerApp, token: str) -> type[BaseHTTPRequestHandler]:
    class RequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet: CORE polls /status often
            pass

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _handle(self, method: str) -> None:
            given = self.headers.get("X-Worker-Token", "")
            if not hmac.compare_digest(given.encode(), token.encode()):
                self.close_connection = True  # don't read (or wait for) the body of a stranger's request
                self._send(401, {"error": {"code": "unauthorized", "message": "bad worker token"}})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            url = urlsplit(self.path)
            if method == "GET":
                body: Any = dict(parse_qsl(url.query))
            else:
                try:
                    body = json.loads(raw) if raw.strip() else {}
                except ValueError:
                    self._send(400, {"error": {"code": "invalid_json", "message": "the body must be JSON"}})
                    return
                if not isinstance(body, dict):
                    self._send(400, {"error": {"code": "invalid_json", "message": "the body must be a JSON object"}})
                    return
            status, payload = app.dispatch(method, url.path, body)
            self._send(status, payload)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

    return RequestHandler


def parent_alive(pid: int) -> bool:
    """Whether process ``pid`` still exists (POSIX; on Windows use :func:`watch_parent`)."""
    try:
        os.kill(pid, 0)  # signal 0 only checks the process exists
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def watch_parent(app: WorkerApp, pid: int) -> None:
    """Shut the worker down when CORE's process (``pid``) goes away, however it ended."""
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            if ctypes.get_last_error() == 87:  # ERROR_INVALID_PARAMETER: no such process, CORE has already gone
                print(f"[{app.name}] CORE (pid {pid}) has already gone; shutting down", flush=True)
                app.shutdown(0)
                return
            print(f"[{app.name}] can't watch CORE's process {pid}; it will stop this worker itself", flush=True)
            return
        kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)  # INFINITE; ctypes releases the GIL while it waits
        kernel32.CloseHandle(handle)
    else:
        while parent_alive(pid) and not app.stopping.is_set():
            time.sleep(0.5)
        if app.stopping.is_set():
            return
    print(f"[{app.name}] CORE (pid {pid}) has gone; shutting down", flush=True)
    app.shutdown(0)
