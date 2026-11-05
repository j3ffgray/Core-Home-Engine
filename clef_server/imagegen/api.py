"""Image generation over WebSocket (live re-rendering) and REST (one image).

WebSocket ``/v1/image/ws``: one session per connection, opened when you connect. JSON text
messages carry a ``type`` and an optional ``id`` echoed back.

Client -> server
    set      {prompt?, seed?, steps?, width?, height?, images?: [base64], mode?: "on_change" | "continuous",
              variation?, randomize?, max_fps?, format?: "jpeg" | "png" | "webp", quality?, render?}
             Merges into the session's parameters. A change to anything that affects the picture
             queues a new frame; while one is rendering, further changes are merged and only the
             newest set is drawn next. ``images`` replaces the reference images ([] clears them).
             ``render: true`` forces a frame even if nothing changed.
    <binary> a new reference image #0 (e.g. a camera or sketch frame). Queues a frame.
    render   {}                 draw a frame now with the current parameters
    pause    {}  /  resume {}   stop or restart a continuous stream
    stats    {}                 ping {ts?}

Server -> client
    ready    {protocol, model, mock, state, session_id, params, limits}
    params   {params, version}  after each set
    image    {seq, version, seed, phase, width, height, steps, format, mime, bytes,
              timing: {prompt_ms, denoise_ms, decode_ms, encode_ms, render_ms, queue_ms}, fps}
             immediately followed by one binary message with the encoded image.
    error    {error: {code, message}}     stats {…}     pong {ts}

REST ``POST /v1/image/generate`` with JSON {prompt, seed?, steps?, width?, height?, images?, format?,
quality?} returns the image itself, with the timings in ``X-Image-*`` headers.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ..auth import require_api_key, websocket_authorized
from ..errors import ClefError, InputError
from ..services import ServiceStopped
from .engine import BaseImageEngine, ImageSession, Rendered, decode_image_b64, default_params, parse_params

log = logging.getLogger("clef_server.image.ws")
router = APIRouter(prefix="/v1/image", tags=["image"], dependencies=[Depends(require_api_key)])
ws_router = APIRouter()


def get_engine(request: Request) -> BaseImageEngine:
    engine = getattr(request.app.state, "imagegen", None)
    if engine is None:
        raise ServiceStopped("the image generation service is switched off")
    return engine


class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="What to draw")
    seed: int | None = None
    steps: int | None = None
    width: int | None = None
    height: int | None = None
    images: list[str] = Field(default_factory=list, description="Reference images, base64 or data: URLs")
    format: str | None = Field(None, description="jpeg (default) | png | webp")
    quality: int | None = None


@router.post("/generate", summary="Draw one image", response_class=Response,
             responses={200: {"content": {"image/jpeg": {}, "image/png": {}, "image/webp": {}}}})
async def generate(request: Request, body: GenerateRequest) -> Response:
    engine = get_engine(request)
    settings = engine.settings
    if len(body.images) > settings.image_max_refs:
        raise InputError(f"at most {settings.image_max_refs} reference images")
    params = parse_params(default_params(settings), body.model_dump(exclude_none=True, exclude={"images"}), settings)
    refs = [decode_image_b64(v, settings) for v in body.images]
    rendered: Rendered = await engine.generate(params, refs)
    t = rendered.meta["timing"]
    headers = {f"X-Image-{k.replace('_ms', '').title()}-Ms": str(v) for k, v in t.items()}
    headers.update({"X-Image-Seed": str(rendered.meta["seed"]), "Cache-Control": "no-store"})
    return Response(rendered.data, media_type=rendered.meta["mime"], headers=headers)


@router.get("/status", summary="Model, sessions, timings and GPU memory")
async def status(request: Request) -> dict[str, Any]:
    return get_engine(request).info()


class ImageConnection:
    def __init__(self, websocket: WebSocket, engine: BaseImageEngine, session: ImageSession) -> None:
        self.ws = websocket
        self.engine = engine
        self.session = session
        self.sender = asyncio.create_task(self._send_loop())

    async def _send_loop(self) -> None:
        session = self.session
        while True:
            item = await session.outbox.get()
            if isinstance(item, Rendered):
                await self.ws.send_text(json.dumps(item.meta, separators=(",", ":")))
                await self.ws.send_bytes(item.data)
                session.inflight = max(0, session.inflight - 1)
                self.engine.wake()
            else:
                await self.ws.send_text(json.dumps(item, separators=(",", ":")))

    def reply(self, msg: dict[str, Any], type_: str, **data: Any) -> None:
        out = {"type": type_, **data}
        if "id" in msg:
            out["id"] = msg["id"]
        self.session.outbox.put_nowait(out)

    async def handle(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        engine, session = self.engine, self.session
        if kind == "set":
            if "images" in msg:
                # decoding a few reference images can take a moment; keep the event loop free
                await asyncio.to_thread(engine.update, session, msg)
            else:
                engine.update(session, msg)
            self.reply(msg, "params", params=session.params.public(), version=session.version,
                       refs=len(session.refs))
        elif kind == "render":
            session.force = True
            engine.wake()
        elif kind in ("pause", "resume"):
            session.paused = kind == "pause"
            engine.wake()
            self.reply(msg, "params", params=session.params.public(), version=session.version, paused=session.paused)
        elif kind == "stats":
            self.reply(msg, "stats", session=session.info(), engine=engine.info())
        elif kind == "ping":
            self.reply(msg, "pong", ts=msg.get("ts"))
        else:
            raise InputError(f"unknown message type {kind!r}")

    async def run(self) -> None:
        engine, session = self.engine, self.session
        s = engine.settings
        session.outbox.put_nowait({
            "type": "ready", "protocol": 1, "model": s.image_model, "mock": engine.mock, "state": engine.state,
            "error": engine.error, "session_id": session.id, "params": session.params.public(),
            "limits": {"max_side": s.image_max_side, "max_refs": s.image_max_refs, "formats": ["jpeg", "png", "webp"]},
        })
        while True:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1000))
            if message.get("bytes") is not None:
                try:
                    await asyncio.to_thread(engine.set_reference, session, message["bytes"])
                except ClefError as exc:
                    session.outbox.put_nowait({"type": "error", "error": exc.to_dict()})
                continue
            try:
                msg = json.loads(message.get("text") or "")
                if not isinstance(msg, dict):
                    raise ValueError
            except ValueError:
                session.outbox.put_nowait({"type": "error", "error": {"code": "invalid_json",
                                                                      "message": "messages must be JSON objects"}})
                continue
            try:
                await self.handle(msg)
            except ClefError as exc:
                self.reply(msg, "error", error=exc.to_dict())
            except Exception as exc:  # noqa: BLE001
                log.exception("image websocket handler failed")
                self.reply(msg, "error", error={"code": "internal_error", "message": str(exc)})

    def close(self) -> None:
        self.engine.close_session(self.session)
        self.sender.cancel()


@ws_router.websocket("/v1/image/ws")
async def image_websocket(websocket: WebSocket) -> None:
    if not websocket_authorized(websocket):
        await websocket.close(code=4401, reason="missing or invalid API key")
        return
    engine = getattr(websocket.app.state, "imagegen", None)
    await websocket.accept()
    if engine is None:
        await websocket.send_text(json.dumps({"type": "error", "error": {
            "code": "service_stopped", "message": "the image generation service is switched off"}}))
        await websocket.close(code=1013)
        return
    try:
        session = engine.open_session()
    except ClefError as exc:
        await websocket.send_text(json.dumps({"type": "error", "error": exc.to_dict()}))
        await websocket.close(code=1013)
        return
    connection = ImageConnection(websocket, engine, session)
    try:
        await connection.run()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        connection.close()
