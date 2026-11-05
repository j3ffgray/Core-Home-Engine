"""Shutting the whole server down from the console or the API.

``POST /v1/system/shutdown`` (admin) does this, in order:

1. marks the server as shutting down: ``/health`` and ``/v1/services`` report it, and services
   can no longer be switched on;
2. tells every open live-event stream (``/v1/lights/events``, ``/v1/ha/events``) to end;
3. stops every service, last first: the content store closes its database, Home Assistant and
   Amaran disconnect, and the Clef model is unloaded from the GPU. The on/off switches are
   *not* changed, so the next start brings back the same services;
4. ends the process.
   * In a console window (``start.cmd``), uvicorn is told to exit, and the window returns to its prompt.
   * As a Windows service, the service asks Windows to stop it (``sc.exe stop``). A plain exit would
     look like a crash and trigger the service's restart-on-failure. If that request fails (for
     example when the service runs under an account that may not stop services), the server exits
     anyway after a short wait.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import time
from typing import Any

from .errors import ClefError

log = logging.getLogger("clef_server.lifecycle")

# The uvicorn.Server running this app, registered by ``python -m clef_server``.
server: Any = None


def stopping() -> bool:
    """True once the server has been asked to exit (Ctrl+C, the Windows service stopping, or Shut Down).

    Long-lived responses (the server-sent event streams) check this so they end promptly and uvicorn's
    graceful shutdown doesn't time out waiting for them.
    """
    return server is not None and bool(getattr(server, "should_exit", False))
SERVICE_STOP_WAIT_S = 20.0  # after asking Windows to stop the service, exit anyway if it hasn't ended us
_task: asyncio.Task | None = None


class ShuttingDown(ClefError):
    status_code = 503
    code = "shutting_down"


def windows_service() -> str | None:
    return os.environ.get("CLEF_WINDOWS_SERVICE") or None


def status(app: Any) -> dict[str, Any] | None:
    return getattr(app.state, "shutdown", None)


def refuse_if_shutting_down(app: Any) -> None:
    if status(app):
        raise ShuttingDown("the server is shutting down")


def request_shutdown(app: Any, *, source: str) -> dict[str, Any]:
    """Start a graceful shutdown in the background (idempotent). Returns the shutdown status."""
    global _task
    if status(app):
        return status(app)  # type: ignore[return-value]
    service = windows_service()
    app.state.shutdown = {
        "state": "shutting_down",
        "requested_at": time.time(),
        "source": source,
        "mode": "windows_service" if service else "console",
        "windows_service": service,
        "step": "starting",
    }
    log.warning("Shutdown requested from %s; stopping every service, then the server", source)
    _task = asyncio.get_running_loop().create_task(_run(app), name="server-shutdown")
    return app.state.shutdown


def _end_event_streams(app: Any) -> None:
    for name in ("amaran", "ha"):
        client = getattr(app.state, name, None)
        if client is not None:
            try:
                client._broadcast({"type": "shutdown"})
            except Exception:  # noqa: BLE001
                pass


async def _run(app: Any) -> None:
    info = app.state.shutdown
    await asyncio.sleep(0.3)  # let the HTTP reply reach the caller first
    try:
        info["step"] = "closing event streams"
        _end_event_streams(app)
        info["step"] = "stopping services"
        await app.state.services.shutdown()
        log.info("All services stopped")
    except Exception:  # noqa: BLE001 - the process ends either way
        log.exception("error while stopping services; exiting anyway")
    info["step"] = "exiting"
    service = windows_service()
    if service and await _stop_windows_service(service):
        info["step"] = "waiting for Windows to stop the service"
        await asyncio.sleep(SERVICE_STOP_WAIT_S)  # Windows normally ends us well before this
        log.warning("Windows didn't stop the service in time; exiting")
    exit_process()


async def _stop_windows_service(name: str) -> bool:
    def run() -> subprocess.CompletedProcess:
        return subprocess.run(["sc.exe", "stop", name], capture_output=True, text=True, timeout=15)

    try:
        result = await asyncio.to_thread(run)
    except Exception as exc:  # noqa: BLE001
        log.warning("Couldn't ask Windows to stop the %s service (%s); exiting instead. "
                    "The service may restart itself.", name, exc)
        return False
    if result.returncode != 0:
        log.warning("Windows refused to stop the %s service (%s); exiting instead. The service may restart itself.",
                    name, (result.stdout or result.stderr).strip().splitlines()[-1:] or result.returncode)
        return False
    log.info("Asked Windows to stop the %s service", name)
    return True


def exit_process() -> None:
    """Tell uvicorn to finish (closing connections) and return; without one, act like Ctrl+C."""
    if server is not None:
        server.should_exit = True
    else:
        signal.raise_signal(signal.SIGINT)
