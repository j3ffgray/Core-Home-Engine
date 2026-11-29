"""MotionBricks over REST and WebSocket: the standard job API (``jobs.job_router``) plus the pose library.

``POST /v1/motionbricks/jobs`` with JSON, for example::

    {"mode": "keys", "keys": "core://kimodo/jobs/ab12/keys.json"}       # or the keys themselves, or an upload
    {"mode": "keys", "keys": [{"pose": {"library": "idle"}, "at": [0, 0]},
                              {"pose": {"library": "crouch"}, "at": [2, 1], "facing_deg": 90, "hold_s": 0.5}]}
    {"mode": "locomotion", "timeline": [{"t": 0, "speed": 1.4, "heading_deg": 0},
                                        {"t": 3, "speed": 2.5, "heading_deg": 90}], "duration_s": 5}
    {"mode": "primitive", "primitives": [{"name": "squat", "at": [1, 0], "facing_deg": 0}]}

Add ``"start": "core://motionbricks/jobs/<id>/motion.npz"`` to continue from an earlier motion's last frames.
The job's files: ``motion.npz`` (core-motion), ``motion.bvh``, ``contacts.json``, ``plan.json``.

The library: ``GET /v1/motionbricks/library`` lists what pose sources can name; ``POST`` saves a pose or clip
(``{"name", "source": "core://.../motion.npz", "frame"?}``) or a key list (``source`` = a keys.json URI).
``GET /v1/motionbricks/preview/{job_id}`` returns a job's frames for the test page's player.
"""

from __future__ import annotations

import base64
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from ..auth import require_api_key
from ..errors import InputError
from ..jobs import JobNotFound, job_router, resolve_input
from ..motion import formats
from ..services import ServiceStopped
from .live import MotionBricksLive


def get_engine(conn: Any):
    return getattr(conn.app.state, "motionbricks", None)


def engine_or_stopped(request: Request):
    engine = get_engine(request)
    if engine is None:
        raise ServiceStopped("the MotionBricks service is switched off")
    return engine


library_router = APIRouter(prefix="/v1/motionbricks", tags=["motionbricks"], dependencies=[Depends(require_api_key)])


class SaveRequest(BaseModel):
    name: str = Field(..., description="Library name: letters, digits, '_', '-', '.'")
    source: str = Field(..., description="core:// (or http(s) / data:) URI of a motion.npz or keys.json")
    frame: int | None = Field(None, ge=0, description="Save one frame of a motion as a pose")
    t: float | None = Field(None, ge=0, description="... or the frame at this time (seconds)")
    gait: str | None = None
    style: str | None = None
    speed: str | None = None
    tags: list[str] | None = None
    about: str | None = None
    overwrite: bool = False


@library_router.get("/library", summary="Poses, clips and primitives that pose sources can name")
async def list_library(request: Request, kind: str | None = Query(None, description="pose | clip | primitive"),
                       gait: str | None = None, style: str | None = None, q: str | None = None) -> dict[str, Any]:
    engine = engine_or_stopped(request)
    import asyncio

    entries = await asyncio.to_thread(engine.library.list, kind=kind, gait=gait, style=style, q=q)
    return {"entries": entries, "dir": str(engine.library.dir), "allow_samples": engine.library.allow_samples}


@library_router.post("/library", summary="Save a pose, clip or key list to the library")
async def save_library(request: Request, body: SaveRequest) -> dict[str, Any]:
    engine = engine_or_stopped(request)
    import asyncio

    tmp = Path(tempfile.mkdtemp(prefix="mb-lib-"))
    try:
        path = await resolve_input(request.app, body.source, tmp / "source", max_bytes=engine.max_input_bytes)
        tags = {"gait": body.gait, "style": body.style, "speed": body.speed, "tags": body.tags, "about": body.about}
        entry = await asyncio.to_thread(engine.library.save, body.name, path, frame=body.frame, t=body.t,
                                        tags={k: v for k, v in tags.items() if v is not None}, overwrite=body.overwrite)
    except formats.FormatError as exc:
        raise InputError(str(exc)) from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"saved": entry}


@library_router.get("/preview/{job_id}", summary="A finished job's frames for a player: base64 float32 (T, 127)")
async def preview(request: Request, job_id: str) -> dict[str, Any]:
    engine = engine_or_stopped(request)
    job = engine.get(job_id)
    if "motion.npz" not in job.files:
        raise JobNotFound(f"job {job_id} has no motion.npz ({job.status})")
    m = formats.load_motion(engine.job_dir(job) / "motion.npz")
    rows = np.concatenate([m.root_pos.reshape(-1, 3), m.local_rot.reshape(m.num_frames, -1), m.foot_contacts], axis=1)
    return {"job": job.id, "fps": m.fps, "frames": m.num_frames, "joints": list(m.joint_names),
            "parents": m.parents.tolist(), "rest_local_pos": m.rest_local_pos.tolist(),
            "rest_local_rot": m.rest_local_rot.tolist(), "segments": m.segments.tolist(), "meta": m.meta,
            "data": base64.b64encode(np.ascontiguousarray(rows, dtype="<f4").tobytes()).decode("ascii")}


routers = [job_router("motionbricks", get_engine, live=MotionBricksLive), library_router]
