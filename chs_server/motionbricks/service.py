"""MotionBricks as a switchable service."""

from __future__ import annotations

import time
from typing import Any

from ..services import Service
from .engine import MotionBricksEngine
from .settings import get_motionbricks_settings

STAGE_NAMES = {"plan": "planning the keys", "generate": "generating", "export": "writing the files"}


class MotionBricksService(Service):
    id = "motionbricks"
    name = "MotionBricks"
    description = ("NVIDIA's MotionBricks: key poses, a locomotion timeline (speed and heading over time) or "
                   "primitives in, smooth SOMA motion out (core-motion .npz, BVH, foot contacts), plus a live "
                   "WebSocket character you steer at 30 Hz. Runs in its own worker process and environment "
                   "(TensorRT; an NVIDIA GPU). Code Apache-2.0; weights under the NVIDIA Open Model Agreement.")
    ui = "/ui/motionbricks"
    loggers = ("chs_server.motionbricks",)
    endpoints = [
        {"method": "POST", "path": "/v1/motionbricks/jobs", "about": "queue a job: mode keys | locomotion | primitive"},
        {"method": "POST", "path": "/v1/motionbricks/generate", "about": "queue, wait and return motion.npz"},
        {"method": "GET", "path": "/v1/motionbricks/jobs/{id}", "about": "status, stage, files (motion.npz, motion.bvh, contacts.json)"},
        {"method": "GET", "path": "/v1/motionbricks/schema", "about": "request schema, inputs, outputs, stages"},
        {"method": "GET", "path": "/v1/motionbricks/library", "about": "poses, clips and primitives keys can name"},
        {"method": "POST", "path": "/v1/motionbricks/library", "about": "save a pose/clip (motion.npz) or keys.json URI"},
        {"method": "WS", "path": "/v1/motionbricks/ws", "about": "jobs, and a live session: open, steer, key, primitive"},
        {"method": "GET", "path": "/v1/motionbricks/status", "about": "worker, queue, live sessions, timings"},
    ]

    def __init__(self, app, settings) -> None:
        super().__init__(app, settings)
        self.engine: MotionBricksEngine | None = None
        self.mb = get_motionbricks_settings()

    def default_enabled(self) -> bool:
        return self.mb.enabled

    async def _start(self) -> None:
        self.mb = get_motionbricks_settings()
        engine = MotionBricksEngine(self.settings, self.app, self.mb)
        self.engine = engine
        try:
            await engine.start()
        except Exception:
            await engine.stop()
            self.engine = None
            raise
        self.app.state.motionbricks = engine

    async def _stop(self) -> None:
        engine = self.engine
        self.app.state.motionbricks = None
        self.engine = None
        if engine is not None:
            await engine.stop()

    def health(self) -> tuple[str, str]:
        e = self.engine
        if e is None:
            return "error", "no engine"
        if e.state == "error":
            return "error", e.error or "MotionBricks failed"
        if e.state in ("starting", "loading"):
            secs = time.time() - e.load_started if e.load_started else 0
            took = f" · {secs / 60:.0f} min" if secs >= 90 else ""
            return "busy", f"loading MotionBricks: {e.load_step or 'starting'}{took}"
        mode = "mock worker" if e.mock else f"MotionBricks SOMA · {e.worker_status.get('precision') or e.mb.precision}"
        live = f" · {len(e.sessions)} live" if e.sessions else ""
        queued = f" · {len(e.queue)} queued" if e.queue else ""
        if e.running:
            j = next(iter(e.running.values()))
            return "ok", f"working · {STAGE_NAMES.get(j.stage or '', j.stage or 'starting')}{queued}{live}"
        if e.unloaded:
            return "ok", f"ready · {mode} · unloaded while idle (the next job starts it)"
        return "ok", f"ready · {mode}{live}"

    def details(self) -> dict[str, Any]:
        return self.engine.info() if self.engine is not None else {"enabled_by_default": self.mb.enabled}


SERVICE = MotionBricksService
