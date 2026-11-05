"""Point tracking over WebSocket, plus a little REST for status.

WebSocket ``/v1/track/ws``: one tracking session per connection. JSON text messages carry a
``type`` and an optional ``id`` that is echoed back; video frames go in binary messages.

Client -> server
    start          {max_points?=64, points?: [{id?, x, y}], normalized?=false,
                    policy?: "latest" | "all", threshold?=0.5}
                   Opens a session (closing any open one). Points are in pixels of the frames you
                   send, or 0..1 with normalized. The session gets 16, 64, 256 or 1024 point slots:
                   the smallest that fits max_points (or the starting points).
    <binary>       one encoded frame (JPEG, PNG or WebP). Frames are numbered seq = 0, 1, 2… in the
                   order they arrive.
    frame          {data: base64, id?}           the same, for clients that can't send binary
    points.add     {points: [{id?, x, y}], normalized?}   tracked from the next frame on
    points.remove  {ids: [...]}
    stop           {}                            close the session (the connection stays open)
    stats          {}                            this session's counters and timings
    ping           {ts?}

Server -> client
    ready          {protocol, model, input_px, mock, buckets, max_points, policies}
    started        {session_id, capacity, policy, points: [ids]}
    points.added   {ids, free_slots}         points.removed {ids}
    tracks         {seq, id?, step, width, height, points: [{id, x, y, visible, score}],
                    timing: {decode_ms, queue_ms, gpu_ms, total_ms}, batch, dropped}
                   one per processed frame, in order. ``dropped`` counts frames skipped (policy
                   latest) since the previous result.
    dropped        {seq, reason}             policy "all" only, when the queue is full
    stopped        {session_id, reason}      stats {…}      pong {ts}      error {error: {code, message}}
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, Request, WebSocket, WebSocketDisconnect

from ..auth import require_api_key, websocket_authorized
from ..errors import ClefError, InputError
from ..services import ServiceStopped
from .engine import BUCKETS, BaseTrackEngine, Session

log = logging.getLogger("clef_server.track.ws")
router = APIRouter(prefix="/v1/track", tags=["tracking"], dependencies=[Depends(require_api_key)])
ws_router = APIRouter()


def get_engine(request: Request) -> BaseTrackEngine:
    engine = getattr(request.app.state, "tracker", None)
    if engine is None:
        raise ServiceStopped("the tracking service is switched off")
    return engine


@router.get("/status", summary="Model, sessions, timings and GPU memory")
async def status(request: Request) -> dict[str, Any]:
    return get_engine(request).info()


@router.get("/sessions", summary="Open tracking sessions")
async def sessions(request: Request) -> dict[str, Any]:
    engine = get_engine(request)
    return {"sessions": [s.info() for s in engine.sessions.values()]}


class TrackConnection:
    def __init__(self, websocket: WebSocket, engine: BaseTrackEngine) -> None:
        self.ws = websocket
        self.engine = engine
        self.session: Session | None = None
        self.outbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.pumps: list[asyncio.Task] = []
        self.sender = asyncio.create_task(self._send_loop())

    async def _send_loop(self) -> None:
        while True:
            message = await self.outbox.get()
            await self.ws.send_text(json.dumps(message, separators=(",", ":")))

    async def _pump(self, session: Session) -> None:
        """Forward one session's results (produced by the engine loop) to this connection."""
        while True:
            message = await session.outbox.get()
            await self.outbox.put(message)
            if message.get("type") == "stopped":
                return

    def send(self, message: dict[str, Any]) -> None:
        self.outbox.put_nowait(message)

    def reply(self, msg: dict[str, Any], type_: str, **data: Any) -> None:
        out = {"type": type_, **data}
        if "id" in msg:
            out["id"] = msg["id"]
        self.send(out)

    def _require_session(self) -> Session:
        if self.session is None or self.session.closed:
            raise InputError("no open session; send start first")
        return self.session

    def close_session(self, reason: str) -> None:
        if self.session is not None and not self.session.closed:
            self.engine.close_session(self.session, reason=reason)
        self.session = None

    async def handle(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "start":
            self.close_session("restarted")
            points = msg.get("points") or []
            if not isinstance(points, list):
                raise InputError("points must be a list")
            wanted = max(int(msg.get("max_points") or 0), len(points)) or None
            session = self.engine.open_session(max_points=wanted, policy=msg.get("policy") or "latest",
                                               threshold=float(msg.get("threshold", 0.5)))
            try:
                ids = session.add_points(points, normalized=bool(msg.get("normalized")))
            except ClefError:
                self.engine.close_session(session, reason="bad start")
                raise
            self.session = session
            self.pumps = [p for p in self.pumps if not p.done()]
            self.pumps.append(asyncio.create_task(self._pump(session)))
            self.reply(msg, "started", session_id=session.id, capacity=session.capacity, policy=session.policy,
                       points=ids)
        elif kind == "frame":
            session = self._require_session()
            try:
                data = base64.b64decode(str(msg.get("data") or "").split(",", 1)[-1], validate=True)
            except (binascii.Error, ValueError):
                raise InputError("data must be base64 (a data: URL is fine)") from None
            await self.engine.submit(session, data, client_id=msg.get("id"))
        elif kind == "points.add":
            session = self._require_session()
            ids = session.add_points(msg.get("points") or [], normalized=bool(msg.get("normalized")))
            self.reply(msg, "points.added", ids=ids, free_slots=session.free_slots)
        elif kind == "points.remove":
            session = self._require_session()
            ids = msg.get("ids") or []
            if not isinstance(ids, list):
                raise InputError("ids must be a list")
            self.reply(msg, "points.removed", ids=session.remove_points(ids))
        elif kind == "stop":
            self.close_session("stopped by client")
        elif kind == "stats":
            self.reply(msg, "stats", session=self.session.info() if self.session else None, engine=self.engine.info())
        elif kind == "ping":
            self.reply(msg, "pong", ts=msg.get("ts"))
        else:
            raise InputError(f"unknown message type {kind!r}")

    async def run(self) -> None:
        engine = self.engine
        self.send({"type": "ready", "protocol": 1, "model": engine.model_name, "input_px": engine.input_size,
                   "mock": engine.mock, "state": engine.state, "buckets": list(BUCKETS),
                   "max_points": engine.settings.track_max_points, "policies": ["latest", "all"]})
        timeout = engine.settings.track_idle_timeout_s or None
        while True:
            try:
                message = await asyncio.wait_for(self.ws.receive(), timeout=timeout)
            except asyncio.TimeoutError:
                self.close_session("idle timeout")
                await asyncio.sleep(0.05)
                await self.ws.close(code=1000, reason="idle timeout")
                return
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1000))
            if message.get("bytes") is not None:
                try:
                    await engine.submit(self._require_session(), message["bytes"])
                except ClefError as exc:
                    self.send({"type": "error", "error": exc.to_dict()})
                continue
            try:
                msg = json.loads(message.get("text") or "")
                if not isinstance(msg, dict):
                    raise ValueError
            except ValueError:
                self.send({"type": "error", "error": {"code": "invalid_json", "message": "messages must be JSON objects"}})
                continue
            try:
                await self.handle(msg)
            except ClefError as exc:
                self.reply(msg, "error", error=exc.to_dict())
            except Exception as exc:  # noqa: BLE001
                log.exception("tracking websocket handler failed")
                self.reply(msg, "error", error={"code": "internal_error", "message": str(exc)})

    async def close(self) -> None:
        self.close_session("disconnected")
        for task in (*self.pumps, self.sender):
            task.cancel()


@ws_router.websocket("/v1/track/ws")
async def track_websocket(websocket: WebSocket) -> None:
    if not websocket_authorized(websocket):
        await websocket.close(code=4401, reason="missing or invalid API key")
        return
    engine = getattr(websocket.app.state, "tracker", None)
    await websocket.accept()
    if engine is None:
        await websocket.send_text(json.dumps({"type": "error", "error": {
            "code": "service_stopped", "message": "the tracking service is switched off"}}))
        await websocket.close(code=1013)
        return
    connection = TrackConnection(websocket, engine)
    try:
        await connection.run()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        await connection.close()
