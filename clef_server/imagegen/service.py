"""Image generation (FLUX.2 [klein] 4B) as a switchable service."""

from __future__ import annotations

import asyncio
from typing import Any

from ..services import Service
from .engine import StoppedImageEngine, create_image_engine


class ImageService(Service):
    id = "image"
    name = "Image generation"
    description = ("Black Forest Labs' FLUX.2 [klein] 4B, tuned for fast 512x512 frames: text-to-image and "
                   "editing with reference images. Stream re-renders over WebSocket as the prompt, seed or "
                   "reference changes, or ask for one image over REST.")
    ui = "/ui/image"
    loggers = ("clef_server.image",)
    endpoints = [
        {"method": "WS", "path": "/v1/image/ws", "about": "live session: set params, frames stream back"},
        {"method": "POST", "path": "/v1/image/generate", "about": "one image (JSON in, image out)"},
        {"method": "GET", "path": "/v1/image/status", "about": "model, sessions, timings, GPU memory"},
    ]

    def __init__(self, app, settings) -> None:
        super().__init__(app, settings)
        self._load_task: asyncio.Task | None = None
        self.engine = StoppedImageEngine(settings)

    def default_enabled(self) -> bool:
        return self.settings.image_enabled

    async def _start(self) -> None:
        self.engine = create_image_engine(self.settings)
        self.app.state.imagegen = self.engine
        if self.settings.mock:
            await self.engine.start()
        else:
            self._load_task = asyncio.create_task(self.engine.start(), name="image-start")

    async def _stop(self) -> None:
        engine = self.engine
        self.app.state.imagegen = None
        self.engine = StoppedImageEngine(self.settings)
        if self._load_task is not None and not self._load_task.done():
            self._load_task.cancel()
        self._load_task = None
        await engine.stop()

    def health(self) -> tuple[str, str]:
        e = self.engine
        if e.state == "ready":
            snap = e.timings.snapshot()
            render = (snap.get("render_ms") or {}).get("p50")
            mode = "mock model" if e.mock else f"klein 4B · {self.settings.image_width}x{self.settings.image_height}"
            sessions = len(e.sessions)
            extra = f" · {sessions} session{'s' if sessions != 1 else ''}" if sessions else ""
            extra += f" · {render:.0f} ms/image" if render is not None else ""
            return "ok", f"ready · {mode}{extra}"
        if e.state == "error":
            return "error", e.error or "image model failed to load"
        return "busy", {"loading": "loading FLUX.2 klein…", "warming_up": "warming up…"}.get(e.state, e.state)

    def details(self) -> dict[str, Any]:
        info = self.engine.info()
        info["sessions_open"] = {
            s.id: f"{s.params.mode}{' (paused)' if s.paused else ''} · {s.params.width}x{s.params.height} · "
                  f"{s.params.steps} steps · {len(s.refs)} refs · {s.frames} frames · {s.timings.rate()} fps"
            for s in self.engine.sessions.values()
        } or None
        return info
