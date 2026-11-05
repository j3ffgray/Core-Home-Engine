"""REST endpoints for Home Assistant lights and switches.

Ordinary callers (experiments) see and control only what has been exposed in the console.
Hidden entities answer 404, exactly like ones that don't exist; ``read`` entities answer 403
to commands.

Admin mode: add ``?admin=true`` (or send an ``X-Admin-Key`` header) to see and control every
entity regardless of exposure. It is granted only to admin callers (see ``clef_server.auth``);
without it, exposure applies to everyone, including programs on the server PC itself.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Path, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import lifecycle
from .auth import is_admin, require_admin, require_api_key
from .errors import ClefError
from .homeassistant import HAUnavailable, HomeAssistantClient

router = APIRouter(prefix="/v1/ha", tags=["home assistant"], dependencies=[Depends(require_api_key)])

TARGET = Path(..., description='An entity_id ("light.desk_lamp"), its alias ("desk"), or a comma-separated list.')


def client(request: Request) -> HomeAssistantClient:
    ha = getattr(request.app.state, "ha", None)
    if ha is None:
        raise HAUnavailable("the Home Assistant service is switched off "
                            "(turn it on in the console or POST /v1/services/ha/start)")
    return ha


def admin_mode(request: Request, admin: bool = Query(
        False, description="See and control every entity regardless of exposure (admin callers only)")) -> bool:
    wanted = admin or bool(request.headers.get("x-admin-key"))
    if wanted and not is_admin(request):
        require_admin(request)  # raises 403 with the reason
    return wanted


# --------------------------------------------------------------------------- models


class HASet(BaseModel):
    """Desired state. Send only what should change."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"power": True}, {"brightness": 40}, {"brightness": 75, "transition": 2}, {"power": False, "transition": 5},
    ]})

    power: bool | None = Field(None, description="true = on, false = off")
    brightness: float | None = Field(None, ge=0, le=100, description="Percent; turns the light on. 0 = off.")
    transition: float | None = Field(None, ge=0, le=300, description="Fade time in seconds (lights that support it)")

    @model_validator(mode="after")
    def _something(self) -> "HASet":
        if self.power is None and self.brightness is None:
            raise ValueError("give power and/or brightness")
        return self


class HATransition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transition: float | None = Field(None, ge=0, le=300, description="Fade time in seconds")


class HAAdjust(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"brightness": -10}, {"brightness": 25}]})

    brightness: float = Field(..., ge=-100, le=100, description="Percentage points to add (negative dims)")
    transition: float | None = Field(None, ge=0, le=300)


class ExposureUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"exposure": "control"}, {"exposure": "read", "alias": "desk"}, {"alias": None},
    ]})

    exposure: Literal["hidden", "read", "control"] | None = None
    alias: str | None = Field(None, description='Short name experiments can use ("desk"); null or "" clears it')

    @model_validator(mode="after")
    def _something(self) -> "ExposureUpdate":
        if not self.model_fields_set & {"exposure", "alias"}:
            raise ValueError("give exposure and/or alias")
        return self


# --------------------------------------------------------------------------- helpers


async def _for_each(ha: HomeAssistantClient, entity_ids: list[str], fn) -> dict[str, Any]:
    """Run ``fn(entity_id)`` on every target concurrently; report per-target errors."""
    results = await asyncio.gather(*(fn(e) for e in entity_ids), return_exceptions=True)
    errors, done = [], []
    for entity_id, result in zip(entity_ids, results):
        if isinstance(result, ClefError):
            errors.append({"entity_id": entity_id, **result.to_dict()})
        elif isinstance(result, BaseException):
            raise result
        else:
            done.append(result)
    if errors and not done:
        raise next(r for r in results if isinstance(r, ClefError))
    out: dict[str, Any] = {"entities": [ha.view(e) for e in entity_ids], "results": done}
    if errors:
        out["errors"] = errors
    return out


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event.get('type', 'message')}\ndata: {json.dumps(event, separators=(',', ':'))}\n\n"


# --------------------------------------------------------------------------- read


@router.get("/status", summary="Connection to Home Assistant")
async def status(request: Request) -> dict[str, Any]:
    return client(request).info()


@router.get("/entities", summary="Exposed lights and switches with their current state")
async def list_entities(request: Request, admin: bool = Depends(admin_mode)) -> dict[str, Any]:
    ha = client(request)
    return {**ha.snapshot(admin), "status": ha.info()}


@router.get("/entities/{target}", summary="One or more entities")
async def get_entities(request: Request, target: str = TARGET, admin: bool = Depends(admin_mode)) -> dict[str, Any]:
    ha = client(request)
    return {"entities": [ha.view(e) for e in ha.resolve(target, admin=admin, control=False)]}


@router.get("/events", summary="Server-sent events: snapshot, entity, removed, status")
async def events(request: Request, admin: bool = Depends(admin_mode)) -> StreamingResponse:
    ha = client(request)
    queue = ha.subscribe(admin)

    async def stream():
        try:
            yield _sse({"type": "snapshot", **ha.snapshot(admin), "status": ha.info()})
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
                if event.get("type") == "discovered":
                    event = {"type": "snapshot", **ha.snapshot(admin), "status": ha.info()}
                yield _sse(event)
                if event.get("type") == "shutdown":
                    break
        finally:
            ha.unsubscribe(queue)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# --------------------------------------------------------------------------- control


@router.post("/entities/{target}", summary="Set power and/or brightness (with an optional fade)")
async def set_entities(request: Request, body: HASet, target: str = TARGET,
                       admin: bool = Depends(admin_mode)) -> dict[str, Any]:
    ha = client(request)
    ids = ha.resolve(target, admin=admin, control=True)
    return await _for_each(ha, ids, lambda e: ha.apply(e, power=body.power, brightness=body.brightness,
                                                        transition=body.transition))


@router.post("/entities/{target}/on", summary="Turn on")
async def turn_on(request: Request, target: str = TARGET, body: HATransition | None = Body(None),
                  admin: bool = Depends(admin_mode)) -> dict[str, Any]:
    ha = client(request)
    transition = body.transition if body else None
    return await _for_each(ha, ha.resolve(target, admin=admin, control=True),
                           lambda e: ha.apply(e, power=True, transition=transition))


@router.post("/entities/{target}/off", summary="Turn off")
async def turn_off(request: Request, target: str = TARGET, body: HATransition | None = Body(None),
                   admin: bool = Depends(admin_mode)) -> dict[str, Any]:
    ha = client(request)
    transition = body.transition if body else None
    return await _for_each(ha, ha.resolve(target, admin=admin, control=True),
                           lambda e: ha.apply(e, power=False, transition=transition))


@router.post("/entities/{target}/toggle", summary="Toggle on/off")
async def toggle(request: Request, target: str = TARGET, body: HATransition | None = Body(None),
                 admin: bool = Depends(admin_mode)) -> dict[str, Any]:
    ha = client(request)
    transition = body.transition if body else None
    return await _for_each(ha, ha.resolve(target, admin=admin, control=True),
                           lambda e: ha.toggle(e, transition=transition))


@router.post("/entities/{target}/adjust", summary="Nudge brightness by percentage points")
async def adjust(request: Request, body: HAAdjust, target: str = TARGET,
                 admin: bool = Depends(admin_mode)) -> dict[str, Any]:
    ha = client(request)
    return await _for_each(ha, ha.resolve(target, admin=admin, control=True),
                           lambda e: ha.adjust(e, body.brightness, transition=body.transition))


# --------------------------------------------------------------------------- admin


@router.get("/admin/entities", summary="Every light and switch with its exposure (admin)",
            dependencies=[Depends(require_admin)])
async def admin_entities(request: Request) -> dict[str, Any]:
    ha = client(request)
    return {**ha.snapshot(True), "status": ha.info()}


@router.put("/admin/entities/{entity_id}", summary="Set an entity's exposure and/or alias (admin)",
            dependencies=[Depends(require_admin)])
async def set_exposure(request: Request, body: ExposureUpdate,
                       entity_id: str = Path(..., description="e.g. light.desk_lamp")) -> dict[str, Any]:
    ha = client(request)
    kwargs: dict[str, Any] = {}
    if "exposure" in body.model_fields_set:
        if body.exposure is None:
            raise HTTPException(422, detail={"code": "invalid_request", "message": "exposure can't be null"})
        kwargs["exposure"] = body.exposure
    if "alias" in body.model_fields_set:
        kwargs["alias"] = body.alias
    return {"entity": ha.set_exposure(entity_id, **kwargs)}


@router.post("/admin/refresh", summary="Re-read every light and switch from Home Assistant (admin)",
             dependencies=[Depends(require_admin)])
async def refresh(request: Request) -> dict[str, Any]:
    ha = client(request)
    if not ha.connected:
        raise HAUnavailable(f"not connected to Home Assistant ({ha.last_error or ha.state})")
    counts = await ha.discover()
    return {"counts": counts, **ha.snapshot(True)}
