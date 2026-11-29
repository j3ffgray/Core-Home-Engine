"""Rigging (Puppeteer) as a switchable service."""

from __future__ import annotations

import time
from typing import Any

from ..services import Service
from .engine import RigEngine

STAGE_NAMES = {"prepare": "reading the mesh", "skeleton": "predicting the skeleton", "skinning": "skin weights",
               "export": "writing the GLB"}


class RigService(Service):
    id = "rig"
    name = "Rigging"
    description = ("Seed3D's Puppeteer: send a GLB and get it back rigged, with a skeleton and skin weights, and the "
                   "same materials and textures. Comes with a rig.json of limb labels and IK chains. Uses Puppeteer's "
                   "recommended setup (joint tokens, diverse-pose checkpoint), which runs inside WSL2. One job at a time.")
    ui = "/ui/rig"
    loggers = ("chs_server.rig",)
    endpoints = [
        {"method": "POST", "path": "/v1/rig/jobs", "about": "queue a job: the GLB as the body, a form (-F file=@x.glb) or JSON"},
        {"method": "GET", "path": "/v1/rig/jobs/{id}", "about": "a job's status, stage and progress"},
        {"method": "GET", "path": "/v1/rig/jobs/{id}/rigged.glb", "about": "the rigged GLB (also rig.json, rig.txt, bundle.zip)"},
        {"method": "POST", "path": "/v1/rig/generate", "about": "queue, wait and return the rigged GLB in one call (?format=zip)"},
        {"method": "GET", "path": "/v1/rig/jobs", "about": "recent jobs"},
        {"method": "GET", "path": "/v1/rig/status", "about": "Puppeteer's environment, queue, timings"},
    ]

    def __init__(self, app, settings) -> None:
        super().__init__(app, settings)
        self.engine: RigEngine | None = None

    def default_enabled(self) -> bool:
        return self.settings.rig_enabled

    async def _start(self) -> None:
        engine = RigEngine(self.settings, self.app)
        self.engine = engine
        try:
            await engine.start()
        except Exception:
            await engine.stop()
            self.engine = None
            raise
        self.app.state.rig = engine

    async def _stop(self) -> None:
        engine = self.engine
        self.app.state.rig = None
        self.engine = None
        if engine is not None:
            await engine.stop()

    def health(self) -> tuple[str, str]:
        e = self.engine
        if e is None:
            return "error", "no engine"
        if e.state == "error":
            return "error", e.error or "Puppeteer isn't ready"
        if e.state == "checking":
            return "busy", "checking Puppeteer in WSL…" if e.runner.mode == "wsl" else "checking Puppeteer…"
        queued = f" · {len(e.queue)} queued" if e.queue else ""
        if e.running is not None:
            j = e.running
            return "ok", f"working · {STAGE_NAMES.get(j.stage or '', j.stage or 'starting')} {j.progress:.0%}{queued}"
        mode = "mock" if e.mock else ("Puppeteer in WSL" + (f" ({e.runner.distro})" if e.runner.distro else "")
                                      if e.runner.mode == "wsl" else "Puppeteer")
        p50 = (e.timings.snapshot().get("job_ms") or {}).get("p50")
        extra = f" · {p50 / 1000:.0f} s/rig" if p50 else ""
        return "ok", f"ready · {mode}{extra}"

    def details(self) -> dict[str, Any]:
        if self.engine is None:
            return {}
        info = self.engine.info(gpu=False)  # no nvidia-smi on every console refresh; /v1/rig/status has it
        if info.get("puppeteer", {}).get("checked_at"):
            info["puppeteer"]["checked_s_ago"] = round(time.time() - info["puppeteer"]["checked_at"])
        return info
