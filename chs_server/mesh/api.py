"""3D mesh jobs over REST.

``POST /v1/mesh/jobs`` with JSON::

    {"prompt": "a weathered bronze lion statue",   // and/or
     "image": "<base64 or data: URL>",             // a PNG with transparency skips background removal
     "resolution": "512" | "1024" | "1536",        // detail; 1024 by default
     "seed": 42, "image_seed": 7,                  // mesh seed; klein's seed (default: the mesh seed)
     "steps": 12,                                  // sampler steps for every stage (default: the model's)
     "texture_size": 2048, "decimation_target": 500000, "remesh": true,
     "raw_prompt": false}                          // true: send the prompt to klein without the template

returns ``202`` with the job. Poll ``GET /v1/mesh/jobs/{id}`` (``status``: queued | running | done |
failed | cancelled, plus ``stage`` and ``progress`` 0..1); when it is done, ``urls`` lists the files:
``model.glb`` (the mesh), ``input.png`` (the picture TRELLIS.2 was given) and ``prepared.png`` (after
background removal). ``POST /v1/mesh/generate`` does all of that in one call and answers with the
GLB itself. ``POST /v1/mesh/jobs/form`` takes the same fields as a multipart form, for curl.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field, field_validator

from ..auth import require_api_key
from ..errors import InputError
from ..services import ServiceStopped
from .engine import FILES, JobNotFound, MeshEngine, decode_input_b64, decode_input_image

router = APIRouter(prefix="/v1/mesh", tags=["mesh"], dependencies=[Depends(require_api_key)])


def get_engine(request: Request) -> MeshEngine:
    engine = getattr(request.app.state, "mesh", None)
    if engine is None:
        raise ServiceStopped("the 3D mesh service is switched off")
    return engine


class MeshRequest(BaseModel):
    prompt: str | None = Field(None, description="What to make. Without an image, FLUX.2 klein draws it first")
    image: str | None = Field(None, description="Base64 or a data: URL. With a prompt, klein edits it first")
    resolution: Literal["512", "1024", "1536"] | None = Field(None, description="Detail (default 1024)")
    seed: int | None = None
    image_seed: int | None = Field(None, description="klein's seed for a prompt (default: the mesh seed)")
    steps: int | None = Field(None, ge=1, le=50, description="Sampler steps for every stage (default: the model's)")
    texture_size: int | None = Field(None, description="512 | 1024 | 2048 | 4096")
    decimation_target: int | None = Field(None, ge=10_000, le=2_000_000, description="Mesh simplification target")
    remesh: bool | None = None
    image_size: int | None = Field(None, description="Size of the picture klein draws for a prompt")
    raw_prompt: bool = Field(False, description="Send the prompt to klein as-is, without the object template")

    @field_validator("resolution", mode="before")
    @classmethod
    def _res(cls, value: Any) -> Any:
        return str(value) if value is not None else None

    def options(self) -> dict[str, Any]:
        return self.model_dump(exclude={"prompt", "image"}, exclude_none=True)


async def _submit(engine: MeshEngine, prompt: str | None, image_bytes: bytes | None, image_b64: str | None,
                  options: dict[str, Any]):
    s = engine.settings
    image = None
    if image_bytes:
        image = await asyncio.to_thread(decode_input_image, image_bytes, s)
    elif image_b64:
        image = await asyncio.to_thread(decode_input_b64, image_b64, s)
    return engine.submit(prompt=prompt, image=image, options=options)


@router.post("/jobs", status_code=202, summary="Queue a mesh job (prompt and/or image)")
async def create_job(request: Request, body: MeshRequest) -> dict[str, Any]:
    engine = get_engine(request)
    job = await _submit(engine, body.prompt, None, body.image, body.options())
    return engine.public(job)


@router.post("/jobs/form", status_code=202, summary="Queue a mesh job from a multipart form")
async def create_job_form(request: Request) -> dict[str, Any]:
    engine = get_engine(request)
    form = await request.form()
    upload = form.get("image")
    data = await upload.read() if isinstance(upload, UploadFile) or hasattr(upload, "read") else None
    fields = {k: v for k, v in form.items() if k not in ("image", "prompt") and isinstance(v, str) and v != ""}
    for name in ("remesh", "raw_prompt"):
        if name in fields:
            fields[name] = fields[name].lower() in ("1", "true", "yes", "on")
    try:
        options = MeshRequest(**fields).options()
    except ValueError as exc:
        raise InputError(str(exc)) from None
    prompt = form.get("prompt") if isinstance(form.get("prompt"), str) else None
    job = await _submit(engine, prompt, data or None, None, options)
    return engine.public(job)


@router.post("/generate", summary="Make a mesh and return the GLB (waits for the job)", response_class=Response,
             responses={200: {"content": {"model/gltf-binary": {}}}})
async def generate(request: Request, body: MeshRequest,
                   timeout: float = Query(3600, ge=1, description="Seconds to wait before answering 504")) -> Response:
    engine = get_engine(request)
    job = await _submit(engine, body.prompt, None, body.image, body.options())
    try:
        await engine.wait(job, timeout)
    except asyncio.TimeoutError:
        return JSONResponse(status_code=504, content={"error": {"code": "timeout", "message": f"job {job.id} is still "
                                                                f"{job.status}; poll /v1/mesh/jobs/{job.id}"}, "job": engine.public(job)})
    if job.status != "done":
        status = 409 if job.status == "cancelled" else 502
        return JSONResponse(status_code=status, content={"error": job.error or {"code": job.status, "message": job.status},
                                                         "job": engine.public(job)})
    headers = {"X-Mesh-Job": job.id, "X-Mesh-Seed": str(job.params["seed"]), "Cache-Control": "no-store",
               "X-Mesh-Time-Ms": str(job.timings.get("job_ms", ""))}
    return FileResponse(engine.job_dir(job) / "model.glb", media_type=FILES["model.glb"], headers=headers,
                        filename=f"core-mesh-{job.id}.glb")


@router.get("/jobs", summary="Recent jobs, newest first")
async def list_jobs(request: Request, limit: int = Query(50, ge=1, le=500)) -> dict[str, Any]:
    engine = get_engine(request)
    return {"jobs": engine.list(limit), "queued": len(engine.queue)}


@router.get("/jobs/{job_id}", summary="One job's status, stage and progress")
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


@router.get("/jobs/{job_id}/{name}", summary="A job's file: model.glb, input.png, prepared.png or upload.png")
async def job_file(request: Request, job_id: str, name: str, download: bool = False) -> FileResponse:
    engine = get_engine(request)
    job = engine.get(job_id)
    if name not in FILES or name not in job.files:
        raise JobNotFound(f"job {job_id} has no {name}; it has {', '.join(job.files) or 'no files yet'}")
    path = engine.job_dir(job) / name
    return FileResponse(path, media_type=FILES[name], headers={"Cache-Control": "private, max-age=86400"},
                        filename=f"core-mesh-{job.id}-{name}" if download else None)


@router.get("/status", summary="Worker, queue, timings and GPU memory")
async def status(request: Request) -> dict[str, Any]:
    return get_engine(request).info()
