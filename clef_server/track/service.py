"""Point tracking (TAPNext++) as a switchable service."""

from __future__ import annotations

import asyncio
from typing import Any

from ..services import Service
from .engine import StoppedTrackEngine, create_track_engine


class TrackService(Service):
    id = "track"
    name = "Point tracking"
    description = ("Google DeepMind's TAPNext++: open a session with points to follow, stream video frames over "
                   "WebSocket, and get each point's position and visibility back for every frame. Live sessions "
                   "are batched together on the GPU.")
    ui = "/ui/track"
    loggers = ("clef_server.track",)
    endpoints = [
        {"method": "WS", "path": "/v1/track/ws", "about": "tracking session: start, frames in, tracks out"},
        {"method": "GET", "path": "/v1/track/status", "about": "model, sessions, timings, GPU memory"},
        {"method": "GET", "path": "/v1/track/sessions", "about": "open sessions"},
    ]

    def __init__(self, app, settings) -> None:
        super().__init__(app, settings)
        self._load_task: asyncio.Task | None = None
        self.engine = StoppedTrackEngine(settings)

    def default_enabled(self) -> bool:
        return self.settings.track_enabled

    async def _start(self) -> None:
        self.engine = create_track_engine(self.settings)
        self.app.state.tracker = self.engine
        if self.settings.mock:
            await self.engine.start()
        else:
            # The checkpoint may need downloading first; the service runs and reports "loading" meanwhile.
            self._load_task = asyncio.create_task(self.engine.start(), name="track-start")

    async def _stop(self) -> None:
        engine = self.engine
        self.app.state.tracker = None
        self.engine = StoppedTrackEngine(self.settings)
        if self._load_task is not None and not self._load_task.done():
            self._load_task.cancel()
        self._load_task = None
        await engine.stop()

    def health(self) -> tuple[str, str]:
        e = self.engine
        if e.state == "ready":
            fwd = e.timings.snapshot().get("per_frame_ms") or {}
            p50 = fwd.get("p50")
            mode = "mock model" if e.mock else f"{e.model_name} · {e.input_size}px"
            sessions = len(e.sessions)
            extra = f" · {sessions} session{'s' if sessions != 1 else ''}" if sessions else ""
            extra += f" · {p50:.1f} ms/frame" if p50 is not None else ""
            return "ok", f"ready · {mode}{extra}"
        if e.state == "error":
            return "error", e.error or "tracker failed to load"
        return "busy", {"loading": "loading TAPNext++…", "warming_up": "warming up…"}.get(e.state, e.state)

    def details(self) -> dict[str, Any]:
        info = self.engine.info()
        info["sessions_open"] = {
            s.id: f"{len(s.slot_of)} points / {s.capacity} slots · {s.policy} · {s.processed} frames · "
                  f"{s.timings.rate()} fps · {s.dropped} skipped · state {s.state_bytes / 1e6:.0f} MB"
            for s in self.engine.sessions.values()
        } or None
        return info
