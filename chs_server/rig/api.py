"""Rigging jobs over REST: send a GLB, get it back skinned to a Puppeteer skeleton.

``POST /v1/rig/jobs`` takes the GLB any of three ways:

* the file itself as the body: ``curl --data-binary @robot.glb -H "Content-Type: model/gltf-binary" .../v1/rig/jobs``
  (options in the query string: ``?seed=1&skinning=false&name=robot.glb``);
* a form upload: ``curl -F file=@robot.glb -F seed=1 .../v1/rig/jobs``;
* JSON: ``{"glb": "<base64 or data: URL>"}``, or ``{"mesh_job": "<id>"}`` to rig a 3D-mesh (TRELLIS.2)
  job's ``model.glb`` straight from its folder, plus ``seed`` / ``skinning`` / ``name``.

It answers ``202`` with the job. Poll ``GET /v1/rig/jobs/{id}`` (``status``: queued | running | done |
failed | cancelled, plus ``stage``: prepare | skeleton | skinning | export, and ``progress`` 0..1).
When it's done, ``urls`` lists the files: ``rigged.glb`` (the upload with a skin, same materials and
textures), ``rig.json`` (joint tree with bone names, limb labels, IK chains), ``rig.txt`` (Puppeteer's
text format), ``input.glb``, and the Puppeteer logs. ``bundle.zip`` has the first three together.

``POST /v1/rig/generate`` does it all in one call and answers with ``rigged.glb`` (``?format=zip``: the
bundle). ``rig.json`` is inside the GLB too, as the ``Rig`` node's ``extras.core_rig``.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field, ValidationError

from ..auth import require_api_key
from ..errors import InputError, TooLargeError
from ..services import ServiceStopped
from .engine import FILES, JobNotFound, RigEngine, RigJob

router = APIRouter(prefix="/v1/rig", tags=["rig"], dependencies=[Depends(require_api_key)])


def get_engine(request: Request) -> RigEngine:
    engine = getattr(request.app.state, "rig", None)
    if engine is None:
        raise ServiceStopped("the rigging service is switched off")
    return engine


class RigRequest(BaseModel):
    glb: str | None = Field(None, description="The GLB as base64 (a data: URL is fine)")
    mesh_job: str | None = Field(None, description="Rig the model.glb of this 3D-mesh job instead")
    name: str | None = Field(None, description="A file name for the job (shown in the console, used in bundle.zip)")
    seed: int | None = Field(None, description="Puppeteer's sampling seed (default CHS_RIG_SEED)")
    skinning: bool | None = Field(None, description="false = skip Puppeteer's skinning and use geometric weights")


_BODY_DOC = {"requestBody": {"required": True, "content": {
    "model/gltf-binary": {"schema": {"type": "string", "format": "binary"}},
    "multipart/form-data": {"schema": {"type": "object", "properties": {
        "file": {"type": "string", "format": "binary"}, "seed": {"type": "integer"}, "skinning": {"type": "boolean"}}}},
    "application/json": {"schema": RigRequest.model_json_schema()},
}}}


async def _read_input(request: Request, engine: RigEngine, query: dict[str, Any]) -> dict[str, Any]:
    """The GLB and options from whichever form the request took."""
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    limit = engine.max_upload_bytes()
    declared = int(request.headers.get("content-length") or 0)
    if declared > limit * (1.4 if ctype == "application/json" else 1.0) + 65536:
        raise TooLargeError(f"the upload is {declared / 1e6:.1f} MB; the limit is {engine.settings.rig_max_upload_mb:g} MB "
                            "(CHS_RIG_MAX_UPLOAD_MB)")
    options = {k: v for k, v in query.items() if k in ("seed", "skinning") and v is not None}
    name = query.get("name")
    if ctype == "application/json":
        try:
            body = RigRequest(**(await request.json()))
        except (ValueError, ValidationError, TypeError) as exc:
            raise InputError(f"bad JSON body: {exc}") from None
        options.update(body.model_dump(include={"seed", "skinning"}, exclude_none=True))
        if bool(body.glb) == bool(body.mesh_job):
            raise InputError("send exactly one of glb (base64) or mesh_job (a 3D-mesh job id)")
        if body.mesh_job:
            data = await asyncio.to_thread(engine.mesh_glb, body.mesh_job)
            return {"data": data, "name": body.name or f"mesh-{body.mesh_job}.glb", "options": options,
                    "source": "mesh", "mesh_job": body.mesh_job}
        try:
            data = await asyncio.to_thread(base64.b64decode, body.glb.split(",", 1)[-1], validate=True)
        except (binascii.Error, ValueError):
            raise InputError("glb must be base64 (a data: URL is fine)") from None
        return {"data": data, "name": body.name or name or "upload.glb", "options": options, "source": "upload"}
    if ctype == "multipart/form-data":
        form = await request.form()
        upload = form.get("file") or form.get("glb")
        if not (isinstance(upload, UploadFile) or hasattr(upload, "read")):
            raise InputError("the form needs a file field: curl -F file=@model.glb")
        data = await upload.read()
        for k in ("seed", "skinning"):
            v = form.get(k)
            if isinstance(v, str) and v != "":
                options[k] = v
        form_name = form.get("name")
        return {"data": data, "name": (form_name if isinstance(form_name, str) and form_name else None)
                or getattr(upload, "filename", None) or name or "upload.glb", "options": options, "source": "upload"}
    return {"data": await request.body(), "name": name or "upload.glb", "options": options, "source": "upload"}


async def _submit(request: Request, query: dict[str, Any]) -> tuple[RigEngine, RigJob]:
    engine = get_engine(request)
    got = await _read_input(request, engine, query)
    job = await engine.submit(got["data"], name=got["name"], options=got["options"], source=got["source"],
                              mesh_job=got.get("mesh_job"))
    return engine, job


@router.post("/jobs", status_code=202, summary="Queue a rigging job (a GLB as the body, a form, or JSON)",
             openapi_extra=_BODY_DOC)
async def create_job(request: Request, name: str | None = Query(None, description="File name for the job"),
                     seed: int | None = Query(None), skinning: bool | None = Query(None)) -> dict[str, Any]:
    engine, job = await _submit(request, {"name": name, "seed": seed, "skinning": skinning})
    return engine.public(job)


@router.post("/generate", summary="Rig a GLB and return the rigged GLB (waits for the job)", response_class=Response,
             openapi_extra=_BODY_DOC,
             responses={200: {"content": {"model/gltf-binary": {}, "application/zip": {}}}})
async def generate(request: Request, name: str | None = Query(None), seed: int | None = Query(None),
                   skinning: bool | None = Query(None),
                   format: Literal["glb", "zip"] = Query("glb", description="glb: rigged.glb · zip: rigged.glb + rig.json + rig.txt"),
                   timeout: float = Query(3600, ge=1, description="Seconds to wait before answering 504")) -> Response:
    engine, job = await _submit(request, {"name": name, "seed": seed, "skinning": skinning})
    try:
        await engine.wait(job, timeout)
    except asyncio.TimeoutError:
        return JSONResponse(status_code=504, content={"error": {"code": "timeout", "message": f"job {job.id} is still "
                                                                f"{job.status}; poll /v1/rig/jobs/{job.id}"}, "job": engine.public(job)})
    if job.status != "done":
        status = 409 if job.status == "cancelled" else 502
        return JSONResponse(status_code=status, content={"error": job.error or {"code": job.status, "message": job.status},
                                                         "job": engine.public(job)})
    st = job.stats
    headers = {"X-Rig-Job": job.id, "X-Rig-Joints": str(st.get("joints", "")), "X-Rig-Skin-Weights": str(st.get("skin_weights", "")),
               "X-Rig-Json": f"/v1/rig/jobs/{job.id}/rig.json", "X-Rig-Time-Ms": str(job.timings.get("job_ms", "")),
               "Cache-Control": "no-store"}
    base = Path(job.name).stem or "model"
    if format == "zip":
        data = await asyncio.to_thread(engine.bundle, job)
        headers["Content-Disposition"] = f'attachment; filename="{base}_rig.zip"'
        return Response(data, media_type="application/zip", headers=headers)
    return FileResponse(engine.job_dir(job) / "rigged.glb", media_type=FILES["rigged.glb"], headers=headers,
                        filename=f"{base}_rigged.glb")


@router.get("/jobs", summary="Recent jobs, newest first")
async def list_jobs(request: Request, limit: int = Query(50, ge=1, le=500)) -> dict[str, Any]:
    engine = get_engine(request)
    return {"jobs": engine.list(limit), "queued": len(engine.queue)}


@router.get("/jobs/{job_id}", summary="One job's status, stage, progress and results")
async def get_job(request: Request, job_id: str) -> dict[str, Any]:
    engine = get_engine(request)
    return engine.public(engine.get(job_id))


@router.post("/jobs/{job_id}/cancel", summary="Cancel a queued or running job")
async def cancel_job(request: Request, job_id: str) -> dict[str, Any]:
    engine = get_engine(request)
    return engine.public(await engine.cancel(job_id))


@router.delete("/jobs/{job_id}", summary="Delete a finished job and its files")
async def delete_job(request: Request, job_id: str) -> dict[str, Any]:
    get_engine(request).delete(job_id)
    return {"deleted": job_id}


@router.get("/jobs/{job_id}/{name}", summary="A job's file: rigged.glb, rig.json, rig.txt, bundle.zip, input.glb or a log")
async def job_file(request: Request, job_id: str, name: str, download: bool = False) -> Response:
    engine = get_engine(request)
    job = engine.get(job_id)
    base = Path(job.name).stem or "model"
    if name == "bundle.zip":
        data = await asyncio.to_thread(engine.bundle, job)
        return Response(data, media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{base}_rig.zip"'})
    if name not in FILES or name not in job.files:
        raise JobNotFound(f"job {job_id} has no {name}; it has {', '.join(job.files) or 'no files yet'}")
    out_name = {"rigged.glb": f"{base}_rigged.glb", "rig.json": f"{base}_rig.json", "rig.txt": f"{base}_rig.txt"}.get(name, name)
    return FileResponse(engine.job_dir(job) / name, media_type=FILES[name], headers={"Cache-Control": "private, max-age=86400"},
                        filename=out_name if download else None)


@router.get("/status", summary="Puppeteer's environment, queue and timings")
async def status(request: Request) -> dict[str, Any]:
    engine = get_engine(request)
    return await asyncio.to_thread(engine.info)


@router.post("/check", summary="Check Puppeteer's environment again (after running setup-rig.cmd)")
async def recheck(request: Request) -> dict[str, Any]:
    engine = get_engine(request)
    await engine.recheck()
    return await asyncio.to_thread(engine.info)
