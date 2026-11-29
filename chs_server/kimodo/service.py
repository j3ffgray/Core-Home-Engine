"""Text to SOMA motion (NVIDIA Kimodo) as a switchable service."""

from __future__ import annotations

import time
from typing import Any

from ..services import Service
from .engine import KimodoEngine
from .settings import KimodoSettings

STAGE_NAMES = {"encode": "reading the prompts", "sample": "sampling", "export": "writing the motion"}


class KimodoService(Service):
    id = "kimodo"
    name = "Kimodo motion"
    description = ("NVIDIA's Kimodo: text prompts (one, or a timeline that runs into each other) and optional "
                   "kinematic constraints in, SOMA motion (core-motion) and its key poses (core-posekeys) out, at "
                   "30 fps. Kimodo runs in its own worker process and environment; one job at a time, the rest "
                   "queue. The model is unloaded after a while without jobs.")
    ui = "/ui/kimodo"
    loggers = ("chs_server.kimodo",)
    endpoints = [
        {"method": "POST", "path": "/v1/kimodo/jobs", "about": "queue a job: prompts (+ constraints, samples, seed)"},
        {"method": "GET", "path": "/v1/kimodo/jobs/{id}", "about": "a job's status, stage, progress and files"},
        {"method": "GET", "path": "/v1/kimodo/jobs/{id}/motion.npz", "about": "the motion (also keys.json, motion.bvh)"},
        {"method": "POST", "path": "/v1/kimodo/generate", "about": "queue, wait and return motion.npz in one call"},
        {"method": "GET", "path": "/v1/kimodo/schema", "about": "what a job takes and makes"},
        {"method": "GET", "path": "/v1/kimodo/status", "about": "worker, model, queue, timings, GPU memory"},
        {"method": "WS", "path": "/v1/kimodo/ws", "about": "submit and watch jobs"},
    ]

    def __init__(self, app, settings) -> None:
        super().__init__(app, settings)
        self.engine: KimodoEngine | None = None

    def default_enabled(self) -> bool:
        return KimodoSettings().enabled

    async def _start(self) -> None:
        engine = KimodoEngine(self.settings, self.app, KimodoSettings())
        self.engine = engine
        try:
            await engine.start()
        except Exception:
            await engine.stop()
            self.engine = None
            raise
        self.app.state.kimodo = engine

    async def _stop(self) -> None:
        engine = self.engine
        self.app.state.kimodo = None
        self.engine = None
        if engine is not None:
            await engine.stop()

    def health(self) -> tuple[str, str]:
        e = self.engine
        if e is None:
            return "error", "no engine"
        if e.state == "error":
            return "error", e.error or "Kimodo failed"
        mode = "mock generator" if e.mock else f"{e.ks.model} · text encoder on {e.ks.text_encoder_device}"
        queued = f" · {len(e.queue)} queued" if e.queue else ""
        if e.state == "starting":
            return "busy", "starting the Kimodo worker"
        if e.model_state == "loading":
            secs = time.time() - e.load_started if e.load_started else 0
            took = f" · {secs / 60:.0f} min" if secs >= 90 else ""
            return "busy", f"loading Kimodo: {e.load_step or 'starting'}{took}{queued}"
        if e.running:
            job = next(iter(e.running.values()))
            return "ok", f"working · {STAGE_NAMES.get(job.stage or '', job.stage or 'starting')} {job.progress:.0%}{queued}"
        if e.model_state == "error":
            return "warn", f"Kimodo failed to load: {e.model_error}; the next job tries again"
        if e.model_state == "unloaded":
            idle = e.ks.idle_unload_s
            after = f"{idle / 60:.0f} min" if idle >= 120 else f"{idle:.0f} s"
            return "ok", f"idle · {mode} · unloaded after {after} without jobs (the next job loads it)"
        p50 = (e.timings.snapshot().get("job_ms") or {}).get("p50")
        extra = f" · {p50 / 1000:.1f} s/job" if p50 else ""
        return "ok", f"ready · {mode}{extra}"

    def details(self) -> dict[str, Any]:
        return self.engine.info() if self.engine is not None else {}


SERVICE = KimodoService
