"""The CORE side of a worker process (the worker side is ``workerkit``).

:class:`WorkerProcess` starts a worker script in its own Python environment, passes its output to
CORE's log (``chs_server.<name>.worker``), turns its ``@@core`` lines into events, and talks to it
over HTTP on 127.0.0.1 with a per-start token. Stopping it ends the process, which hands back
every byte of GPU and system memory it held.

    worker = WorkerProcess("kimodo", python=venv_python(ROOT / ".venv-kimodo"), script=WORKER,
                           args=["--model", name], env={"HF_HOME": settings.hf_home},
                           on_event=engine.on_worker_event, on_exit=engine.on_worker_exit)
    await worker.start()               # returns once the worker is listening
    status = await worker.get("/status")
    r = await worker.post("/run", {...}, timeout=600)
    await worker.stop()
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import signal
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable

import httpx

from .config import ROOT

EVENT_PREFIX = "@@core "
TOKEN_ENV = "CORE_WORKER_TOKEN"
# CORE's own environment, which must not leak into a worker running in another venv.
FOREIGN_ENV = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")

log = logging.getLogger("chs_server.workerproc")


def venv_python(venv_dir: str | Path) -> str:
    """The Python interpreter inside a virtual environment folder."""
    venv = Path(venv_dir)
    return str(venv / "Scripts" / "python.exe") if os.name == "nt" else str(venv / "bin" / "python")


class WorkerProcess:
    """One worker process. ``on_event(event)`` gets every ``@@core`` event (``listening`` included)
    and ``on_exit(returncode)`` the exit, both on the event loop's thread. ``on_exit`` is called
    for planned stops too; check ``stopping`` to tell them apart."""

    def __init__(self, name: str, *, python: str, script: Path, args: list[str] | None = None,
                 env: dict[str, str | None] | None = None,
                 on_event: Callable[[dict[str, Any]], None] | None = None,
                 on_exit: Callable[[int | None], None] | None = None,
                 start_timeout_s: float = 60.0, cwd: Path = ROOT) -> None:
        self.name = name
        self.python = str(python)
        self.script = Path(script)
        self.args = [str(a) for a in (args or [])]
        self.extra_env = dict(env or {})
        self.on_event = on_event
        self.on_exit = on_exit
        self.start_timeout_s = float(start_timeout_s)
        self.cwd = Path(cwd)
        self.token = secrets.token_urlsafe(24)
        self.log = logging.getLogger(f"chs_server.{name}.worker")
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.pid: int | None = None
        self.returncode: int | None = None
        self.client: httpx.AsyncClient | None = None
        self.tail: deque[str] = deque(maxlen=40)
        self.stopping = False
        self._listening: asyncio.Future | None = None
        self._reader: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    # -- starting ------------------------------------------------------------------

    def command(self) -> list[str]:
        return [self.python, "-u", str(self.script), "--port", "0", "--parent-pid", str(os.getpid()), *self.args]

    def environment(self) -> dict[str, str]:
        env = dict(os.environ)
        if os.path.normcase(os.path.abspath(self.python)) != os.path.normcase(os.path.abspath(sys.executable)):
            for name in FOREIGN_ENV:
                env.pop(name, None)
        env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", TOKEN_ENV: self.token})
        for key, value in self.extra_env.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = str(value)
        return env

    async def start(self) -> None:
        """Start the process and wait for its ``listening`` event. Raises ``FileNotFoundError`` for a
        missing interpreter or script and ``RuntimeError`` (with the worker's last output) if it
        exits or doesn't start in time."""
        if (os.sep in self.python or "/" in self.python) and not Path(self.python).exists():
            raise FileNotFoundError(f"no Python for the {self.name} worker at {self.python}")
        if not self.script.exists():
            raise FileNotFoundError(f"no {self.name} worker script at {self.script}")
        self.stopping = False
        self._loop = asyncio.get_running_loop()
        self._listening = self._loop.create_future()
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True  # its own process group, so its children can be ended with it
        self.log.info("starting the %s worker: %s %s", self.name, self.python, self.script.name)
        # stdin is NUL, not a pipe: the worker watches CORE's pid instead (a thread blocked reading a pipe can
        # freeze other threads' subprocess calls on Windows).
        self.proc = subprocess.Popen(self.command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, env=self.environment(), cwd=str(self.cwd), **kwargs)
        self.pid = self.proc.pid
        self._reader = threading.Thread(target=self._read, name=f"{self.name}-worker-output", daemon=True)
        self._reader.start()
        threading.Thread(target=self._wait, name=f"{self.name}-worker-wait", daemon=True).start()
        try:
            self.port = await asyncio.wait_for(asyncio.shield(self._listening), self.start_timeout_s)
        except asyncio.TimeoutError:
            await self.stop()
            raise RuntimeError(f"the {self.name} worker didn't start within {self.start_timeout_s:.0f} s"
                               + self.tail_text()) from None
        except RuntimeError as exc:  # it exited before listening
            await asyncio.sleep(0.05)  # let the reader thread collect the last lines
            raise RuntimeError(f"{exc}{self.tail_text()}") from None
        self.client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}", trust_env=False,
                                        headers={"X-Worker-Token": self.token}, timeout=httpx.Timeout(10.0))
        self.log.info("the %s worker is up (pid %s, port %s)", self.name, self.pid, self.port)

    def tail_text(self, lines: int = 8) -> str:
        """The worker's last few output lines, ready to append to an error message."""
        last = [line for line in self.tail if line.strip()][-lines:]
        return (". Last output:\n" + "\n".join(last)) if last else ""

    # -- output --------------------------------------------------------------------

    def _read(self) -> None:
        """Runs on a thread: worker output -> CORE's log, and events -> the loop. (It may never see the
        end of the output: a child the worker started can hold the pipe open. ``_wait`` notices the exit.)"""
        assert self.proc is not None and self.proc.stdout is not None
        loop = self._loop
        for raw in iter(self.proc.stdout.readline, b""):
            text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            line = text.split("\r")[-1].rstrip()  # progress bars redraw with carriage returns
            if not line:
                continue
            if line.startswith(EVENT_PREFIX):
                try:
                    event = json.loads(line[len(EVENT_PREFIX):])
                except ValueError:
                    self.log.warning("unreadable worker event: %s", line)
                    continue
                if isinstance(event, dict) and loop is not None and not loop.is_closed():
                    loop.call_soon_threadsafe(self._event, event)
                continue
            self.tail.append(line)
            lowered = line.lower()
            level = logging.WARNING if ("error" in lowered or "traceback" in lowered or "warning" in lowered) else logging.INFO
            self.log.log(level, "%s", line)

    def _wait(self) -> None:
        """Runs on a thread: notice the worker's exit, end what it left behind, and tell the loop."""
        assert self.proc is not None
        code = self.proc.wait()
        self._reader.join(timeout=1.0)  # its last lines, for the error message
        self.returncode = code
        self._kill_tree()  # children it started (compilers, loaders) mustn't outlive it
        loop = self._loop
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._exited, code)
            except RuntimeError:  # the loop closed in between
                pass

    def _kill_tree(self) -> None:
        """Kill the worker and every process it started (POSIX: its process group; Windows: its tree,
        which only works while the worker itself is still running)."""
        pid = self.pid
        if pid is None:
            return
        if os.name == "nt":
            if self.proc is not None and self.proc.poll() is None:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def _event(self, event: dict[str, Any]) -> None:
        if event.get("event") == "listening" and self._listening is not None and not self._listening.done():
            try:
                self._listening.set_result(int(event["port"]))
            except (KeyError, TypeError, ValueError):
                self._listening.set_exception(RuntimeError(f"the {self.name} worker sent a bad listening event: {event}"))
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:  # noqa: BLE001
                self.log.exception("the %s worker's event handler failed", self.name)

    def _exited(self, code: int | None) -> None:
        if self._listening is not None and not self._listening.done():
            if self.stopping:
                self._listening.cancel()
            else:
                self._listening.set_exception(RuntimeError(f"the {self.name} worker exited with code {code} while starting"))
        if not self.stopping:
            self.log.log(logging.INFO if code == 75 else logging.ERROR, "the %s worker exited (code %s)%s",
                         self.name, code, "" if code == 75 else self.tail_text())
        if self.on_exit is not None:
            try:
                self.on_exit(code)
            except Exception:  # noqa: BLE001
                self.log.exception("the %s worker's exit handler failed", self.name)

    # -- talking to it -------------------------------------------------------------

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _client(self) -> httpx.AsyncClient:
        if self.client is None:
            raise RuntimeError(f"the {self.name} worker isn't running")
        return self.client

    async def get(self, path: str, timeout: float | None = 10.0) -> dict[str, Any]:
        """GET ``path`` and return its JSON (whatever the status code)."""
        r = await self._client().get(path, timeout=httpx.Timeout(timeout, connect=5.0))
        return r.json()

    async def post(self, path: str, body: dict[str, Any] | None = None, timeout: float | None = 10.0) -> httpx.Response:
        """POST JSON to ``path``; returns the response (check ``status_code``; errors are
        ``{"error": {"code", "message"}}``). ``timeout=None`` waits as long as it takes."""
        return await self._client().post(path, json=body or {}, timeout=httpx.Timeout(timeout, connect=5.0))

    async def stop(self) -> None:
        """Ask the worker to exit, wait up to 10 s, then kill it."""
        self.stopping = True
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None and self.client is not None:
            try:
                await self.post("/shutdown", timeout=3.0)
            except (httpx.HTTPError, OSError):
                pass
        try:
            await asyncio.to_thread(proc.wait, 10 if self.client is not None else 0.5)
        except subprocess.TimeoutExpired:
            self.log.warning("the %s worker didn't exit; killing it", self.name)
            await asyncio.to_thread(self._kill_tree)
            if proc.poll() is None:
                proc.kill()
            await asyncio.to_thread(proc.wait, 10)
        if self.client is not None:
            await self.client.aclose()
            self.client = None
