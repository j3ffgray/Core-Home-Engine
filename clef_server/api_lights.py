"""REST endpoints for Amaran lights (through the Amaran Desktop app)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, Path, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import lifecycle
from .amaran import EFFECTS, AmaranClient, AmaranUnavailable
from .auth import require_admin, require_api_key
from .errors import ClefError, InputError

router = APIRouter(prefix="/v1/lights", tags=["lights"], dependencies=[Depends(require_api_key)])

TARGET = Path(..., description='A light or scene: its id ("key-light"), name ("Key Light"), node_id, '
                                '"all", or a comma-separated list of these.')


def client(request: Request) -> AmaranClient:
    amaran = getattr(request.app.state, "amaran", None)
    if amaran is None:
        raise AmaranUnavailable("the lights service is switched off (turn it on in the console or POST /v1/services/lights/start)")
    return amaran


# --------------------------------------------------------------------------- models


class LightSet(BaseModel):
    """Desired state. Send only what should change; one colour mode at most."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"power": True, "intensity": 40, "cct": 5600},
        {"hue": 210, "saturation": 80, "intensity": 25},
        {"color": "#FF5500"},
        {"effect": "candle", "intensity": 30},
        {"power": False},
    ]})

    power: bool | None = Field(None, description="true = on, false = off (sleep)")
    intensity: float | None = Field(None, ge=0, le=100, description="Percent, 0.1 resolution")
    cct: int | None = Field(None, ge=1000, le=20000, description="Colour temperature in Kelvin")
    hue: float | None = Field(None, ge=0, le=360, description="HSI hue, degrees")
    saturation: float | None = Field(None, ge=0, le=100, description="HSI saturation, percent")
    color: str | None = Field(None, pattern=r"^#?[0-9A-Fa-f]{6}$", description="RGB hex, e.g. #FF5500")
    effect: str | None = Field(None, pattern=r"^[a-z0-9_]+$", description="Effect id; see GET /v1/lights/effects")
    preset: str | int | None = Field(None, description="Preset id; see GET /v1/lights/presets")

    @model_validator(mode="after")
    def _one_mode(self) -> "LightSet":
        modes = [name for name, on in (("cct", self.cct is not None),
                                       ("hsi", self.hue is not None or self.saturation is not None),
                                       ("color", self.color is not None), ("effect", self.effect is not None),
                                       ("preset", self.preset is not None)) if on]
        if len(modes) > 1:
            raise ValueError(f"pick one colour mode, got {', '.join(modes)}")
        if not modes and self.power is None and self.intensity is None:
            raise ValueError("nothing to change")
        return self


class LightAdjust(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"intensity": -10}, {"cct": 200}]})

    intensity: float | None = Field(None, ge=-100, le=100, description="Percentage points to add")
    cct: int | None = Field(None, ge=-10000, le=10000, description="Kelvin to add")

    @model_validator(mode="after")
    def _something(self) -> "LightAdjust":
        if self.intensity is None and self.cct is None:
            raise ValueError("give intensity and/or cct")
        return self


class RawCommand(BaseModel):
    """Escape hatch: any Amaran Desktop action, sent as-is (intensity stays in per-mille here)."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"action": "get_device_list"},
        {"action": "set_intensity", "target": "key-light", "args": {"intensity": 500}},
    ]})

    action: str = Field(..., pattern=r"^[a-z0-9_]+$")
    target: str | None = Field(None, description="Light/scene id, name or node_id (resolved like the path param)")
    node_id: str | None = Field(None, description="Raw node_id, sent without lookup")
    args: dict[str, Any] = Field(default_factory=dict)
    timeout_s: float | None = Field(None, gt=0, le=60)


# --------------------------------------------------------------------------- helpers


async def _for_each(amaran: AmaranClient, node_ids: list[str], fn) -> dict[str, Any]:
    """Run ``fn(node_id)`` on every target concurrently; report per-target errors."""
    results = await asyncio.gather(*(fn(n) for n in node_ids), return_exceptions=True)
    errors = []
    for node_id, result in zip(node_ids, results):
        if isinstance(result, ClefError):
            errors.append({"node_id": node_id, **result.to_dict()})
        elif isinstance(result, BaseException):
            raise result
    if errors and len(errors) == len(node_ids):
        first = next(r for r in results if isinstance(r, ClefError))
        raise first
    out: dict[str, Any] = {"lights": [amaran.node_view(n) for n in amaran.expand(node_ids) if n in amaran.devices]}
    if any(n in amaran.scenes for n in node_ids):
        out["scenes"] = [amaran.node_view(n) for n in node_ids if n in amaran.scenes]
    if errors:
        out["errors"] = errors
    return out


# --------------------------------------------------------------------------- routes (static paths first)


@router.get("", summary="List lights and scenes with their last known state")
async def list_lights(request: Request) -> dict[str, Any]:
    amaran = client(request)
    return {**amaran.snapshot(), "status": amaran.info()}


@router.get("/status", summary="Connection to Amaran Desktop")
async def status(request: Request) -> dict[str, Any]:
    return client(request).info()


@router.post("/refresh", summary="Re-read lights, scenes, presets, quickshots and every light's state")
async def refresh(request: Request) -> dict[str, Any]:
    amaran = client(request)
    if not amaran.connected:
        amaran.resolve("all")  # raises a clear 503
    return await amaran.discover()


@router.get("/effects", summary="Built-in effect ids for {\"effect\": ...}")
async def effects() -> dict[str, Any]:
    return {"effects": [{"id": k, "name": v} for k, v in EFFECTS.items()]}


@router.get("/presets", summary="Saved presets (from Amaran Desktop)")
async def presets(request: Request) -> dict[str, Any]:
    return {"presets": client(request).presets}


@router.get("/quickshots", summary="Saved quickshots (from Amaran Desktop)")
async def quickshots(request: Request) -> dict[str, Any]:
    return {"quickshots": client(request).quickshots}


@router.post("/quickshots/{quickshot_id}", summary="Apply a quickshot")
async def apply_quickshot(request: Request, quickshot_id: str) -> dict[str, Any]:
    amaran = client(request)
    qid: Any = int(quickshot_id) if quickshot_id.isdigit() else quickshot_id
    reply = await amaran.request("set_quickshot", None, {"quickshot_id": qid})
    return {"ok": True, "data": reply.data}


@router.post("/command", summary="Send any Amaran Desktop action (raw protocol escape hatch; admin)",
             dependencies=[Depends(require_admin)])
async def raw_command(request: Request, body: RawCommand) -> dict[str, Any]:
    amaran = client(request)
    node_id = body.node_id
    if body.target:
        resolved = amaran.resolve(body.target)
        if len(resolved) != 1:
            raise InputError("command target must resolve to exactly one node")
        node_id = resolved[0]
    reply = await amaran.request(body.action, node_id, body.args, timeout=body.timeout_s)
    return {"ok": reply.ok, "action": reply.action, "node_id": reply.node_id, "code": reply.code,
            "data": reply.data, "raw": reply.raw}


@router.get("/events", summary="Server-sent events: light state changes and connection status")
async def events(request: Request) -> StreamingResponse:
    amaran = client(request)
    queue = amaran.subscribe()

    async def stream():
        try:
            yield _sse({"type": "snapshot", **amaran.snapshot(), "status": amaran.info()})
            quiet = 0
            while True:
                try:
                    # wake every second so a shutdown ends the stream promptly (uvicorn waits only 10 s)
                    event = await asyncio.wait_for(queue.get(), timeout=1)
                except asyncio.TimeoutError:
                    if lifecycle.stopping():
                        break
                    quiet += 1
                    if quiet >= 15:
                        quiet = 0
                        if await request.is_disconnected():
                            break
                        yield ": keep-alive\n\n"
                    continue
                quiet = 0
                yield _sse(event)
                if event.get("type") == "shutdown":
                    break
        finally:
            amaran.unsubscribe(queue)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event.get('type', 'message')}\ndata: {json.dumps(event, separators=(',', ':'))}\n\n"


# --------------------------------------------------------------------------- per-target routes


@router.get("/{target}", summary="One or more lights; ?refresh=true asks the lights first")
async def get_light(request: Request, target: str = TARGET,
                    refresh: bool = Query(False, description="Query Amaran Desktop instead of using the cache")) -> dict[str, Any]:
    amaran = client(request)
    node_ids = amaran.resolve(target)
    if refresh:
        await asyncio.gather(*(amaran.refresh_node(n) for n in amaran.expand(node_ids) if n in amaran.devices))
    out: dict[str, Any] = {"lights": [amaran.node_view(n) for n in amaran.expand(node_ids) if n in amaran.devices]}
    scenes = [amaran.node_view(n) for n in node_ids if n in amaran.scenes]
    if scenes:
        out["scenes"] = scenes
    return out


@router.post("/{target}", summary="Set power, intensity and one colour mode (CCT, HSI, RGB, effect or preset)")
async def set_light(request: Request, body: LightSet, target: str = TARGET) -> dict[str, Any]:
    amaran = client(request)
    node_ids = amaran.resolve(target)
    fields = body.model_dump(exclude_none=True)
    return await _for_each(amaran, node_ids, lambda n: amaran.apply(n, **fields))


@router.post("/{target}/on", summary="Turn on")
async def turn_on(request: Request, target: str = TARGET) -> dict[str, Any]:
    amaran = client(request)
    return await _for_each(amaran, amaran.resolve(target), lambda n: amaran.apply(n, power=True))


@router.post("/{target}/off", summary="Turn off (sleep)")
async def turn_off(request: Request, target: str = TARGET) -> dict[str, Any]:
    amaran = client(request)
    return await _for_each(amaran, amaran.resolve(target), lambda n: amaran.apply(n, power=False))


@router.post("/{target}/toggle", summary="Toggle power")
async def toggle(request: Request, target: str = TARGET) -> dict[str, Any]:
    amaran = client(request)
    return await _for_each(amaran, amaran.resolve(target), lambda n: amaran.request("toggle_sleep", n))


@router.post("/{target}/adjust", summary="Nudge intensity (percentage points) and/or CCT (Kelvin)")
async def adjust(request: Request, body: LightAdjust, target: str = TARGET) -> dict[str, Any]:
    amaran = client(request)

    async def one(node_id: str) -> None:
        if body.intensity is not None:
            await amaran.request("increase_intensity", node_id, {"delta": int(round(body.intensity * 10))})
        if body.cct is not None:
            await amaran.request("increase_cct", node_id, {"delta": int(body.cct)})

    return await _for_each(amaran, amaran.resolve(target), one)
