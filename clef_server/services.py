"""The service manager.

ClefServer hosts several independent services in one process. Each can be switched on and off
at runtime from the UI or the API, and the switch is remembered across restarts in
``<data_dir>/services.json``. Until a service has been switched in the UI, its default comes
from its ``CLEF_*_ENABLED`` setting.

Every service reports two things:

* ``state``: where it is in its lifecycle: stopped | starting | running | stopping | error
* ``health``: how it is doing right now: ok | busy | warn | error | off, with a one-line
  ``summary`` for the service list, and service-specific ``details`` for its diagnostics panel.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from . import __version__, logbuffer
from .config import Settings
from .errors import ClefError

log = logging.getLogger("clef_server.services")


class ServiceNotFound(ClefError):
    status_code = 404
    code = "service_not_found"


class ServiceStopped(ClefError):
    status_code = 503
    code = "service_stopped"


class Service:
    id = "service"
    name = "Service"
    description = ""
    ui: str | None = None  # path of the service's test page
    loggers: tuple[str, ...] = ()
    endpoints: list[dict[str, str]] = []

    def __init__(self, app: FastAPI, settings: Settings) -> None:
        self.app = app
        self.settings = settings
        self.state = "stopped"
        self.error: str | None = None
        self.started_at: float | None = None
        self.enabled = False
        self._lock = asyncio.Lock()
        self.log = logging.getLogger(f"clef_server.services.{self.id}")

    @property
    def log_prefixes(self) -> tuple[str, ...]:
        """Loggers whose lines belong in this service's log pane (its own + its lifecycle)."""
        return (*self.loggers, f"clef_server.services.{self.id}")

    # -- to implement -------------------------------------------------------

    def default_enabled(self) -> bool:
        return True

    async def _start(self) -> None:
        raise NotImplementedError

    async def _stop(self) -> None:
        raise NotImplementedError

    def health(self) -> tuple[str, str]:
        """(ok | busy | warn | error, one-line summary) while running."""
        return "ok", "running"

    def details(self) -> dict[str, Any]:
        return {}

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        async with self._lock:
            if self.state in ("running", "starting"):
                return
            self.state, self.error = "starting", None
            self.log.info("starting %s", self.name)
            try:
                await self._start()
            except Exception as exc:  # noqa: BLE001
                self.state = "error"
                self.error = f"{type(exc).__name__}: {exc}"
                self.log.exception("%s failed to start", self.name)
                return
            self.state, self.started_at = "running", time.time()
            self.log.info("%s is running", self.name)

    async def stop(self) -> None:
        async with self._lock:
            if self.state == "stopped":
                return
            self.state = "stopping"
            self.log.info("stopping %s", self.name)
            try:
                await self._stop()
            except Exception as exc:  # noqa: BLE001
                self.log.exception("%s did not stop cleanly", self.name)
                self.error = f"{type(exc).__name__}: {exc}"
            self.state, self.started_at = "stopped", None
            self.log.info("%s stopped", self.name)

    async def restart(self) -> None:
        await self.stop()
        await self.start()

    def info(self, *, full: bool = True) -> dict[str, Any]:
        if self.state == "running":
            health, summary = self.health()
        elif self.state == "error":
            health, summary = "error", self.error or "failed"
        elif self.state in ("starting", "stopping"):
            health, summary = "busy", self.state
        else:
            health, summary = "off", "stopped"
        data: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "state": self.state,
            "enabled": self.enabled,
            "health": health,
            "summary": summary,
            "error": self.error,
            "started_at": self.started_at,
            "uptime_s": round(time.time() - self.started_at, 1) if self.started_at else None,
        }
        if full:
            data.update({
                "description": self.description,
                "ui": self.ui,
                "endpoints": self.endpoints,
                "details": self.details(),
                "log": logbuffer.get().counts_since(self.log_prefixes, 3600),
            })
        return data


class ServiceManager:
    def __init__(self, app: FastAPI, settings: Settings, services: list[Service]) -> None:
        self.app = app
        self.settings = settings
        self.services = {s.id: s for s in services}
        self.state_file = Path(settings.data_dir) / "services.json"
        self.started_at = time.time()
        self._tasks: set[asyncio.Task] = set()

    # -- persistence --------------------------------------------------------

    def _saved(self) -> dict[str, bool]:
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            return {k: bool(v.get("enabled")) for k, v in data.get("services", {}).items() if isinstance(v, dict)}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, AttributeError) as exc:
            log.warning("ignoring unreadable %s: %s", self.state_file, exc)
            return {}

    def _save(self) -> None:
        payload = {"services": {sid: {"enabled": s.enabled} for sid, s in self.services.items()},
                   "updated_at": time.time()}
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_file)
        except OSError as exc:
            log.warning("could not save %s: %s", self.state_file, exc)

    # -- control ------------------------------------------------------------

    def get(self, service_id: str) -> Service:
        try:
            return self.services[service_id]
        except KeyError:
            raise ServiceNotFound(f"no service named {service_id!r}") from None

    async def startup(self) -> None:
        saved = self._saved()
        for service in self.services.values():
            service.enabled = saved.get(service.id, service.default_enabled())
        # Start in the background so the server (and its UI) answers immediately.
        for service in self.services.values():
            if service.enabled:
                self._spawn(service.start())

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def set_enabled(self, service_id: str, enabled: bool, *, wait: bool = False) -> Service:
        service = self.get(service_id)
        service.enabled = enabled
        self._save()
        coro = service.start() if enabled else service.stop()
        if wait:
            await coro
        else:
            self._spawn(coro)
            await asyncio.sleep(0)  # let it flip to starting/stopping before we report
        return service

    async def restart(self, service_id: str, *, wait: bool = False) -> Service:
        service = self.get(service_id)
        if not service.enabled:
            service.enabled = True
            self._save()
        if wait:
            await service.restart()
        else:
            self._spawn(service.restart())
            await asyncio.sleep(0)
        return service

    async def shutdown(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        for service in reversed(list(self.services.values())):
            try:
                await asyncio.wait_for(service.stop(), timeout=30)
            except Exception:  # noqa: BLE001
                log.exception("error stopping %s", service.id)

    # -- reporting ----------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        return {sid: s.info(full=False) for sid, s in self.services.items()}

    def system(self) -> dict[str, Any]:
        s = self.settings
        return {
            "version": __version__,
            "uptime_s": round(time.time() - self.started_at, 1),
            "pid": os.getpid(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "host": s.host,
            "port": s.port,
            "lan_urls": [f"http://{a}:{s.port}/" for a in lan_addresses()],
            "data_dir": str(Path(s.data_dir).resolve()),
            "state_file": str(self.state_file.resolve()),
            "auth_required": bool(s.api_key),
            "mock": s.mock,
            "windows_service": os.environ.get("CLEF_WINDOWS_SERVICE") or None,
            "log_level": s.log_level,
            "shutdown": getattr(self.app.state, "shutdown", None),
        }


def lan_addresses() -> list[str]:
    addresses = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addresses.add(info[4][0])
    except OSError:
        pass
    return sorted(a for a in addresses if not a.startswith("127."))
