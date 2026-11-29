"""Bone labelling over REST and WebSocket.

The standard job API (``chs_server.jobs.job_router``) at ``/v1/bonemap/...``::

    curl -F glb=@robot.glb http://core:8080/v1/bonemap/jobs/form
    curl -H "Content-Type: application/json" -d '{"glb": "core://rig/jobs/<id>/rigged.glb"}' http://core:8080/v1/bonemap/generate

plus saved fixes, one per skeleton (``skeleton_hash`` from a bonemap.json); a saved fix applies to every
later job on the same skeleton (unless the job sends ``use_overrides: false`` or its own ``bone_map``)::

    GET    /v1/bonemap/overrides                    the saved fixes
    GET    /v1/bonemap/overrides/{skeleton_hash}
    PUT    /v1/bonemap/overrides/{skeleton_hash}    body: a core-bonemap, or {"map": {soma_joint: [bones]}}
    DELETE /v1/bonemap/overrides/{skeleton_hash}
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, Request

from ..auth import require_api_key
from ..errors import InputError
from ..jobs import job_router
from ..services import ServiceStopped
from .engine import BonemapEngine


def get_engine(conn: Any) -> BonemapEngine | None:
    return getattr(conn.app.state, "bonemap", None)


def _engine(request: Request) -> BonemapEngine:
    engine = get_engine(request)
    if engine is None:
        raise ServiceStopped("the bonemap service is switched off")
    return engine


overrides_router = APIRouter(prefix="/v1/bonemap/overrides", tags=["bonemap"], dependencies=[Depends(require_api_key)])


@overrides_router.get("", summary="The saved per-skeleton fixes")
async def list_overrides(request: Request) -> dict[str, Any]:
    return {"overrides": _engine(request).list_overrides()}


@overrides_router.get("/{skeleton_hash}", summary="The fix saved for one skeleton")
async def get_override(request: Request, skeleton_hash: str) -> dict[str, Any]:
    return _engine(request).get_override(skeleton_hash)


@overrides_router.put("/{skeleton_hash}", summary="Save a fix for one skeleton (used by later jobs on it)")
async def put_override(request: Request, skeleton_hash: str) -> dict[str, Any]:
    try:
        body = json.loads(await request.body() or b"null")
    except ValueError:
        raise InputError("the body must be JSON") from None
    return _engine(request).put_override(skeleton_hash, body)


@overrides_router.delete("/{skeleton_hash}", summary="Forget the fix saved for one skeleton")
async def delete_override(request: Request, skeleton_hash: str) -> dict[str, Any]:
    _engine(request).delete_override(skeleton_hash)
    return {"deleted": skeleton_hash}


routers = [overrides_router, job_router("bonemap", get_engine)]
