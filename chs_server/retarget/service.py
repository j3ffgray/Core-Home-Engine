"""Retargeting (SOMA motion onto a rigged GLB) as a switchable service. CPU only."""

from __future__ import annotations

from typing import Any

from ..services import Service
from .engine import RetargetEngine
from .settings import RetargetSettings

STAGE_NAMES = {"read": "reading the files", "solve": "solving the poses", "bake": "writing the GLB"}


class RetargetService(Service):
    id = "retarget"
    name = "Retarget"
    description = ("Puts SOMA motion on a rigged character: send the GLB, its bone map and a core-motion file and get the "
                   "GLB back with the motion baked in as a glTF animation (foot IK keeps planted feet still), or stream "
                   "poses over a WebSocket and get the character's bone rotations back live. CPU only.")
    ui = "/ui/retarget"
    loggers = ("chs_server.retarget",)
    endpoints = [
        {"method": "POST", "path": "/v1/retarget/jobs", "about": "queue a job: glb, bonemap and motion as core:// / http(s) / data: URIs + options"},
        {"method": "POST", "path": "/v1/retarget/jobs/form", "about": "the same as a form upload (-F glb=@x.glb -F bonemap=@b.json -F motion=@m.npz)"},
        {"method": "GET", "path": "/v1/retarget/jobs/{id}", "about": "a job's status, stage and progress"},
        {"method": "GET", "path": "/v1/retarget/jobs/{id}/animated.glb", "about": "the GLB with the new clip (also report.json)"},
        {"method": "POST", "path": "/v1/retarget/generate", "about": "queue, wait and return animated.glb in one call"},
        {"method": "WS", "path": "/v1/retarget/ws", "about": "jobs and events; {op: open, glb, bonemap} for a live pose stream"},
        {"method": "GET", "path": "/v1/retarget/schema", "about": "what a job takes and makes"},
        {"method": "GET", "path": "/v1/retarget/status", "about": "queue, timings, live sessions"},
    ]

    def __init__(self, app, settings) -> None:
        super().__init__(app, settings)
        self.engine: RetargetEngine | None = None

    def default_enabled(self) -> bool:
        return RetargetSettings().enabled

    async def _start(self) -> None:
        engine = RetargetEngine(self.settings, self.app, RetargetSettings())
        self.engine = engine
        try:
            await engine.start()
        except Exception:
            await engine.stop()
            self.engine = None
            raise
        self.app.state.retarget = engine

    async def _stop(self) -> None:
        engine = self.engine
        self.app.state.retarget = None
        self.engine = None
        if engine is not None:
            for session in list(engine.live.values()):
                await session.close()
            await engine.stop()

    def health(self) -> tuple[str, str]:
        e = self.engine
        if e is None:
            return "error", "no engine"
        if e.state == "error":
            return "error", e.error or "failed"
        live = f" · {len(e.live)} live" if e.live else ""
        queued = f" · {len(e.queue)} queued" if e.queue else ""
        if e.running:
            j = next(iter(e.running.values()))
            return "ok", f"working · {STAGE_NAMES.get(j.stage or '', j.stage or 'starting')} {j.progress:.0%}{queued}{live}"
        p50 = (e.timings.snapshot().get("job_ms") or {}).get("p50")
        extra = f" · {p50 / 1000:.1f} s/clip" if p50 else ""
        return "ok", f"ready · CPU{extra}{live}"

    def details(self) -> dict[str, Any]:
        return self.engine.info() if self.engine is not None else {}


SERVICE = RetargetService
