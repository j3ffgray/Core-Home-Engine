"""3D mesh generation (TRELLIS.2) as a switchable service."""

from __future__ import annotations

import time
from typing import Any

from ..services import Service
from .engine import MeshEngine

STAGE_NAMES = {"image": "drawing the picture", "prepare": "removing the background", "structure": "structure",
               "shape": "shape", "texture": "texture", "decode": "decoding", "export": "baking textures"}


class MeshService(Service):
    id = "mesh"
    name = "3D meshes"
    description = ("Microsoft's TRELLIS.2 (4B): send an image, a prompt, or both, and get a textured GLB with PBR "
                   "materials. A prompt is drawn into a picture by the Image generation service first. TRELLIS.2 "
                   "runs in its own worker process and environment; one job at a time, the rest queue.")
    ui = "/ui/mesh"
    loggers = ("clef_server.mesh",)
    endpoints = [
        {"method": "POST", "path": "/v1/mesh/jobs", "about": "queue a job: prompt and/or image (base64) + options"},
        {"method": "POST", "path": "/v1/mesh/jobs/form", "about": "the same as a form upload (curl -F image=@chair.jpg)"},
        {"method": "GET", "path": "/v1/mesh/jobs/{id}", "about": "a job's status, stage and progress"},
        {"method": "GET", "path": "/v1/mesh/jobs/{id}/model.glb", "about": "the mesh (also input.png, prepared.png)"},
        {"method": "POST", "path": "/v1/mesh/generate", "about": "queue, wait and return the GLB in one call"},
        {"method": "GET", "path": "/v1/mesh/jobs", "about": "recent jobs"},
        {"method": "GET", "path": "/v1/mesh/status", "about": "worker, queue, timings, GPU memory"},
    ]

    def __init__(self, app, settings) -> None:
        super().__init__(app, settings)
        self.engine: MeshEngine | None = None

    def default_enabled(self) -> bool:
        return self.settings.mesh_enabled

    async def _start(self) -> None:
        engine = MeshEngine(self.settings, self.app)
        self.engine = engine
        try:
            await engine.start()
        except Exception:
            await engine.stop()
            self.engine = None
            raise
        self.app.state.mesh = engine

    async def _stop(self) -> None:
        engine = self.engine
        self.app.state.mesh = None
        self.engine = None
        if engine is not None:
            await engine.stop()

    def health(self) -> tuple[str, str]:
        e = self.engine
        if e is None:
            return "error", "no engine"
        if e.state == "error":
            return "error", e.error or "TRELLIS.2 failed"
        if e.state in ("starting", "loading"):
            secs = time.time() - e.load_started if e.load_started else 0
            took = f" · {secs / 60:.0f} min" if secs >= 90 else ""
            return "busy", f"loading TRELLIS.2: {e.load_step or 'starting'}{took}"
        mode = "mock worker" if e.mock else "TRELLIS.2 4B" + (" · low-VRAM" if self.settings.mesh_low_vram else "")
        queued = f" · {len(e.queue)} queued" if e.queue else ""
        if e.running is not None:
            j = e.running
            return "ok", f"working · {STAGE_NAMES.get(j.stage or '', j.stage or 'starting')} {j.progress:.0%}{queued}"
        p50 = (e.timings.snapshot().get("job_ms") or {}).get("p50")
        extra = f" · {p50 / 1000:.0f} s/mesh" if p50 else ""
        if self.app.state.imagegen is None:
            extra += " · images only (Image generation is off)"
        return "ok", f"ready · {mode}{extra}"

    def details(self) -> dict[str, Any]:
        return self.engine.info() if self.engine is not None else {}
