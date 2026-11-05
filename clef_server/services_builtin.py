"""The Clef decision model, the Amaran lights and Home Assistant, wrapped as switchable services."""

from __future__ import annotations

import asyncio
from typing import Any

from .amaran import AmaranClient
from .engine import StoppedEngine, create_engine
from .homeassistant import HomeAssistantClient
from .services import Service


class ClefService(Service):
    id = "clef"
    name = "Clef decisions"
    description = ("Cloudflare Clef-Flash decision model: send context and typed questions, get a "
                   "probability for every answer in one forward pass. Batches concurrent requests on the GPU.")
    ui = "/ui/clef"
    loggers = ("clef_server.engine", "clef_server.ws", "clef_server.model_store")
    endpoints = [
        {"method": "POST", "path": "/v1/decide", "about": "context + questions -> answers"},
        {"method": "POST", "path": "/v1/decide/batch", "about": "many decisions at once"},
        {"method": "POST", "path": "/v1/systemone", "about": "Jev/SystemOne-compatible"},
        {"method": "POST", "path": "/v1/count_tokens", "about": "token count for a context"},
        {"method": "WS", "path": "/v1/ws", "about": "stateful session protocol"},
    ]

    def __init__(self, app, settings) -> None:
        super().__init__(app, settings)
        self._load_task: asyncio.Task | None = None

    def default_enabled(self) -> bool:
        return self.settings.model_enabled

    async def _start(self) -> None:
        engine = create_engine(self.settings)
        self.app.state.engine = engine
        if self.settings.mock:
            await engine.start()
        else:
            # Loading takes a while; the service is "running" and its health says "loading".
            self._load_task = asyncio.create_task(engine.start(), name="engine-start")

    async def _stop(self) -> None:
        engine = self.app.state.engine
        self.app.state.engine = StoppedEngine(self.settings)
        if self._load_task is not None and not self._load_task.done():
            self._load_task.cancel()
        self._load_task = None
        await engine.stop()

    def health(self) -> tuple[str, str]:
        engine = self.app.state.engine
        if engine.state == "ready":
            stats = engine.stats.snapshot()
            p50 = stats["latency_ms"]["p50"]
            extra = f" · p50 {p50:.0f} ms" if p50 is not None else ""
            mode = "mock model" if self.settings.mock else f"{self.settings.quantization} on {self.settings.device}"
            return "ok", f"ready · {mode}{extra}"
        if engine.state == "error":
            return "error", engine.error or "model failed to load"
        return "busy", {"loading": "loading model…", "warming_up": "warming up…"}.get(engine.state, engine.state)

    def details(self) -> dict[str, Any]:
        return self.app.state.engine.info()


class LightsService(Service):
    id = "lights"
    name = "Amaran lights"
    description = ("Aputure amaran lights through the Amaran Desktop app: read and set power, intensity, "
                   "CCT, HSI, RGB, effects and scenes over REST or server-sent events.")
    ui = "/ui/lights"
    loggers = ("clef_server.amaran", "clef_server.lights")
    endpoints = [
        {"method": "GET", "path": "/v1/lights", "about": "every light and its state"},
        {"method": "POST", "path": "/v1/lights/{target}", "about": "set power / intensity / cct / colour"},
        {"method": "POST", "path": "/v1/lights/{target}/adjust", "about": "nudge intensity or cct"},
        {"method": "GET", "path": "/v1/lights/events", "about": "server-sent state changes"},
        {"method": "GET", "path": "/v1/lights/status", "about": "connection to Amaran Desktop"},
    ]

    def default_enabled(self) -> bool:
        return self.settings.amaran_enabled

    async def _start(self) -> None:
        client = AmaranClient(self.settings)
        await client.start()
        self.app.state.amaran = client

    async def _stop(self) -> None:
        client = getattr(self.app.state, "amaran", None)
        self.app.state.amaran = None
        if client is not None:
            await client.stop()

    def health(self) -> tuple[str, str]:
        client = getattr(self.app.state, "amaran", None)
        if client is None:
            return "error", "no client"
        if client.state == "error":
            return "error", client.last_error or "client error"
        if client.connected:
            lights = len(client.devices)
            noun = "light" if lights == 1 else "lights"
            if client.discovery_error:
                return "warn", f"connected, but {client.discovery_error}"
            return "ok", f"{lights} {noun} · protocol v{client.version}"
        if client.state == "connecting" and not client.last_error:
            return "busy", "connecting to Amaran Desktop…"
        return "warn", "Amaran Desktop not reachable; retrying"

    def details(self) -> dict[str, Any]:
        client = getattr(self.app.state, "amaran", None)
        return client.info() if client is not None else {}


class HomeAssistantService(Service):
    id = "ha"
    name = "Home Assistant"
    description = ("Lights and switches from a Home Assistant instance: on/off, toggle and brightness, with a "
                   "per-device switch for what experiments may see or control through the API.")
    ui = "/ui/ha"
    loggers = ("clef_server.homeassistant",)
    endpoints = [
        {"method": "GET", "path": "/v1/ha/entities", "about": "exposed lights and switches"},
        {"method": "POST", "path": "/v1/ha/entities/{target}", "about": "set power / brightness / transition"},
        {"method": "POST", "path": "/v1/ha/entities/{target}/toggle", "about": "toggle (also /on, /off)"},
        {"method": "POST", "path": "/v1/ha/entities/{target}/adjust", "about": "nudge brightness"},
        {"method": "GET", "path": "/v1/ha/events", "about": "server-sent state changes"},
        {"method": "PUT", "path": "/v1/ha/admin/entities/{id}", "about": "exposure and alias (admin)"},
    ]

    def default_enabled(self) -> bool:
        return self.settings.ha_enabled

    async def _start(self) -> None:
        client = HomeAssistantClient(self.settings)
        await client.start()
        self.app.state.ha = client

    async def _stop(self) -> None:
        client = getattr(self.app.state, "ha", None)
        self.app.state.ha = None
        if client is not None:
            await client.stop()

    def health(self) -> tuple[str, str]:
        client = getattr(self.app.state, "ha", None)
        if client is None:
            return "error", "no client"
        if client.state in ("error", "auth_failed"):
            prefix = "token rejected: " if client.state == "auth_failed" else ""
            return "error", prefix + (client.last_error or "client error")
        if client.state == "unconfigured":
            return "warn", client.last_error or "not configured"
        if client.connected:
            c = client.counts()
            exposed = c["read"] + c["control"]
            return "ok", (f"{c['light']} light{'s' if c['light'] != 1 else ''}, "
                          f"{c['switch']} switch{'es' if c['switch'] != 1 else ''} · {exposed} exposed"
                          + (f" · HA {client.ha_version}" if client.ha_version else ""))
        if client.state in ("starting", "connecting") and not client.last_error:
            return "busy", "connecting to Home Assistant…"
        return "warn", f"Home Assistant not reachable; retrying ({client.last_error})"

    def details(self) -> dict[str, Any]:
        client = getattr(self.app.state, "ha", None)
        return client.info() if client is not None else {}
