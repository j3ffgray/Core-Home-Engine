"""Bone labelling as a switchable service."""

from __future__ import annotations

from typing import Any

from ..services import Service
from .engine import BonemapEngine
from .settings import BonemapSettings

STAGE_NAMES = {"read": "reading the skeleton", "label": "labelling bones", "export": "writing the map"}


class BonemapService(Service):
    id = "bonemap"
    name = "Bone labelling"
    description = ("Send a rigged humanoid GLB (Mixamo, VRM, Unreal, Rigify or a Puppeteer rig from the rigging "
                   "service) and get a core-bonemap: which of its bones play SOMA's 30 joints, its rest pose (T / A) "
                   "and its size against SOMA. Known bone names are read straight off; anything else is worked out "
                   "from the bone tree. Fixes made on the test page are saved per skeleton and reused. CPU only.")
    ui = "/ui/bonemap"
    loggers = ("chs_server.bonemap",)
    endpoints = [
        {"method": "POST", "path": "/v1/bonemap/jobs", "about": "queue a job: {\"glb\": \"core://rig/jobs/<id>/rigged.glb\"}"},
        {"method": "POST", "path": "/v1/bonemap/jobs/form", "about": "the same with an upload (curl -F glb=@robot.glb)"},
        {"method": "GET", "path": "/v1/bonemap/jobs/{id}", "about": "a job's status; files bonemap.json, report.json"},
        {"method": "POST", "path": "/v1/bonemap/generate", "about": "queue, wait and return bonemap.json in one call"},
        {"method": "GET", "path": "/v1/bonemap/overrides/{skeleton_hash}", "about": "the fix saved for a skeleton (PUT to save one)"},
        {"method": "GET", "path": "/v1/bonemap/schema", "about": "inputs, params, outputs"},
        {"method": "GET", "path": "/v1/bonemap/status", "about": "queue and timings"},
    ]

    def __init__(self, app, settings) -> None:
        super().__init__(app, settings)
        self.bm = BonemapSettings()
        self.engine: BonemapEngine | None = None

    def default_enabled(self) -> bool:
        return self.bm.enabled

    async def _start(self) -> None:
        self.bm = BonemapSettings()
        engine = BonemapEngine(self.settings, self.app, self.bm)
        self.engine = engine
        try:
            await engine.start()
        except Exception:
            await engine.stop()
            self.engine = None
            raise
        self.app.state.bonemap = engine

    async def _stop(self) -> None:
        engine = self.engine
        self.app.state.bonemap = None
        self.engine = None
        if engine is not None:
            await engine.stop()

    def health(self) -> tuple[str, str]:
        e = self.engine
        if e is None:
            return "error", "no engine"
        if e.state == "error":
            return "error", e.error or "failed"
        queued = f" · {len(e.queue)} queued" if e.queue else ""
        if e.running:
            j = next(iter(e.running.values()))
            return "ok", f"working · {STAGE_NAMES.get(j.stage or '', j.stage or 'starting')}{queued}"
        n = len(e.list_overrides()) if e.overrides_dir.exists() else 0
        extra = f" · {n} saved fix{'es' if n != 1 else ''}" if n else ""
        return "ok", f"ready · CPU{extra}"

    def details(self) -> dict[str, Any]:
        if self.engine is None:
            return {}
        info = self.engine.info()
        info["settings"] = {"min_confidence": self.bm.min_confidence, "dir": str(self.engine.root),
                            "max_upload_mb": self.bm.max_upload_mb}
        return info


SERVICE = BonemapService
