"""Flow routes: list and switch flows, plan and start runs, watch them, fetch their files, and each flow's page.

``POST /v1/flows/{id}/runs`` with the flow's request (``GET /v1/flows/{id}/schema``) answers ``202`` with the run.
Watch it at ``GET /v1/flows/{id}/runs/{run}`` (``status``: queued | running | done | failed | cancelled, and
``steps``: each step's service, job id, status, stage and progress), or over ``WS /v1/flows/{id}/ws``::

    -> {"op": "start", "request": {...}, "ref": 1}       <- {"event": "accepted", "ref": 1, "run": {...}}
    -> {"op": "watch", "run": "<id>"}                     <- {"event": "snapshot", "run": {...}}
       ("run": null watches every run of the flow)        <- {"event": "run" | "step", ...} as things happen
    -> {"op": "cancel" | "resume", "run": "<id>"}
    -> {"op": "rerun", "run": "<id>", "from": "<step>"}
    -> {"op": "ping"}                                     <- {"event": "pong"}

A flow whose required services are off answers 503 ``flow_blocked`` (naming them). ``auto_start`` (in the request
or ``?auto_start=true``) switches them on first, but only for an admin caller (403 ``admin_required`` otherwise),
unless ``CHS_FLOWS_AUTO_START=true`` allows it for everyone.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any

from fastapi import APIRouter, Body, Depends, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse

from .. import logbuffer
from ..auth import is_admin, require_admin, require_api_key, websocket_authorized
from ..errors import ChsError, InputError
from .manager import FlowManager, FlowStopped

log = logging.getLogger("chs_server.flows.api")

router = APIRouter(tags=["flows"])
_v1 = APIRouter(prefix="/v1/flows", dependencies=[Depends(require_api_key)])
ADMIN = [Depends(require_admin)]
_NO_CACHE = {"Cache-Control": "no-cache"}
_BRIEF_LIMIT = 2048


def manager(app) -> FlowManager:
    flows = getattr(app.state, "flows", None)
    if flows is None:
        raise FlowStopped("flows aren't running")
    return flows


def brief(value: Any) -> Any:
    """The request with long strings (base64 uploads) replaced by their length, for JSON answers."""
    if isinstance(value, str) and len(value) > _BRIEF_LIMIT:
        head = value[:40].split(",", 1)[0] if value.startswith("data:") else value[:24]
        return f"<{len(value)} chars: {head}…>"
    if isinstance(value, dict):
        return {k: brief(v) for k, v in value.items()}
    if isinstance(value, list):
        return [brief(v) for v in value]
    return value


def public_run(run) -> dict[str, Any]:
    out = run.public()
    out["request"] = brief(out["request"])
    return out


@_v1.get("", summary="Every flow with its switch, health and the services it needs")
async def list_flows(request: Request) -> dict[str, Any]:
    return {"flows": await manager(request.app).list_flows()}


@_v1.get("/{flow_id}", summary="One flow: health, services, recent run")
async def get_flow(request: Request, flow_id: str) -> dict[str, Any]:
    return await manager(request.app).info(flow_id)


@_v1.post("/{flow_id}/start", summary="Switch a flow on (remembered across restarts)", dependencies=ADMIN)
async def start_flow(request: Request, flow_id: str) -> dict[str, Any]:
    return await manager(request.app).set_enabled(flow_id, True)


@_v1.post("/{flow_id}/stop", summary="Switch a flow off; cancels its runs (remembered across restarts)",
          dependencies=ADMIN)
async def stop_flow(request: Request, flow_id: str) -> dict[str, Any]:
    return await manager(request.app).set_enabled(flow_id, False)


@_v1.get("/{flow_id}/schema", summary="The request's JSON Schema, and the services the flow uses")
async def flow_schema(request: Request, flow_id: str) -> dict[str, Any]:
    m = manager(request.app)
    flow = m.get(flow_id)
    return {"flow": flow.id, "name": flow.name, "description": flow.description,
            "request": flow.Request.model_json_schema(), "requires": sorted(flow.requires),
            "optional": sorted(flow.optional), "files": getattr(flow, "form_files", {})}


@_v1.post("/{flow_id}/plan", summary="Dry run: the steps a request makes, the services it needs and which are off")
async def plan(request: Request, flow_id: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    out = await manager(request.app).dry_run(flow_id, body)
    out["request"] = brief(out["request"])
    return out


@_v1.post("/{flow_id}/runs", status_code=202, summary="Start a run")
async def create_run(request: Request, flow_id: str, body: dict[str, Any] = Body(...),
                     auto_start: bool | None = Query(None, description="Switch on the services it needs first")
                     ) -> dict[str, Any]:
    run = await manager(request.app).start_run(flow_id, body, auto_start=auto_start, may_auto_start=is_admin(request))
    return public_run(run)


@_v1.post("/{flow_id}/runs/form", status_code=202, summary="Start a run with uploaded files (multipart)")
async def create_run_form(request: Request, flow_id: str, auto_start: bool | None = Query(None)) -> dict[str, Any]:
    """Fields: ``request`` (the JSON request; ``params`` works too) plus files. Each file is kept in the run's
    folder and stands in the request at the path the flow names (``GET .../schema`` → ``files``), e.g. ``glb``
    and ``image`` for the character of animate-character."""
    m = manager(request.app)
    m.get(flow_id)
    form = await request.form()
    raw = form.get("request") or form.get("params") or "{}"
    if not isinstance(raw, str):
        raw = (await raw.read()).decode("utf-8")
    try:
        body = json.loads(raw or "{}")
    except ValueError as exc:
        raise InputError(f"the request field isn't JSON: {exc}") from None
    if not isinstance(body, dict):
        raise InputError("the request field must be a JSON object")
    files: dict[str, tuple[str, bytes, str]] = {}
    for field, value in form.multi_items():
        if not (isinstance(value, UploadFile) or hasattr(value, "read")):
            continue
        data = await value.read()
        mime = getattr(value, "content_type", None) or "application/octet-stream"
        if field == "glb" and mime in ("application/octet-stream", ""):
            mime = "model/gltf-binary"
        files[field] = (getattr(value, "filename", None) or field, data, mime)
    run = await m.start_run(flow_id, body, auto_start=auto_start, may_auto_start=is_admin(request), files=files)
    return public_run(run)


@_v1.get("/{flow_id}/runs", summary="Recent runs, newest first")
async def list_runs(request: Request, flow_id: str, limit: int = Query(50, ge=1, le=500)) -> dict[str, Any]:
    return {"runs": manager(request.app).list_runs(flow_id, limit)}


@_v1.get("/{flow_id}/runs/{run_id}", summary="One run: its plan, each step's job and state, and the outputs")
async def get_run(request: Request, flow_id: str, run_id: str) -> dict[str, Any]:
    return public_run(manager(request.app).get_run(flow_id, run_id))


@_v1.delete("/{flow_id}/runs/{run_id}", summary="Delete a finished run and its files")
async def delete_run(request: Request, flow_id: str, run_id: str) -> dict[str, Any]:
    await manager(request.app).delete(flow_id, run_id)
    return {"deleted": run_id}


@_v1.post("/{flow_id}/runs/{run_id}/resume", status_code=202, summary="Carry on a failed run, reusing finished steps")
async def resume_run(request: Request, flow_id: str, run_id: str,
                     auto_start: bool | None = Query(None)) -> dict[str, Any]:
    return public_run(await manager(request.app).resume(flow_id, run_id, auto_start=auto_start,
                                                        may_auto_start=is_admin(request)))


@_v1.post("/{flow_id}/runs/{run_id}/rerun", status_code=202,
          summary="Run again from a step (and everything after it); without from, the whole run")
async def rerun_run(request: Request, flow_id: str, run_id: str,
                    from_step: str | None = Query(None, alias="from", description="The step to redo"),
                    auto_start: bool | None = Query(None)) -> dict[str, Any]:
    return public_run(await manager(request.app).rerun(flow_id, run_id, from_step, auto_start=auto_start,
                                                       may_auto_start=is_admin(request)))


@_v1.post("/{flow_id}/runs/{run_id}/cancel", summary="Cancel a run and the jobs it has going")
async def cancel_run(request: Request, flow_id: str, run_id: str) -> dict[str, Any]:
    return public_run(await manager(request.app).cancel(flow_id, run_id))


@_v1.get("/{flow_id}/runs/{run_id}/{name}", summary="A run's final file (or run.json)")
async def run_file(request: Request, flow_id: str, run_id: str, name: str, download: bool = False) -> FileResponse:
    path = manager(request.app).run_file(flow_id, run_id, name)
    media = {"glb": "model/gltf-binary", "json": "application/json", "npz": "application/octet-stream",
             "png": "image/png", "bvh": "text/plain"}.get(path.suffix.lstrip(".").lower(), "application/octet-stream")
    return FileResponse(path, media_type=media, headers={"Cache-Control": "private, max-age=3600"},
                        filename=f"{flow_id}-{run_id}-{name}" if download else None)


@_v1.get("/{flow_id}/logs", summary="Recent log lines from one flow", dependencies=ADMIN)
async def flow_logs(request: Request, flow_id: str, after: int = 0, limit: int = Query(200, ge=1, le=2000),
                    level: str = Query("DEBUG")) -> dict[str, Any]:
    prefixes = manager(request.app).log_prefixes(flow_id)
    min_level = logging.getLevelName(level.upper())
    lines = logbuffer.get().tail(prefixes, limit=limit, after=after,
                                 min_level=min_level if isinstance(min_level, int) else logging.DEBUG)
    return {"flow": flow_id, "lines": lines}


router.include_router(_v1)


# ---------------------------------------------------------------------------- the socket


@router.websocket("/v1/flows/{flow_id}/ws")
async def flow_socket(websocket: WebSocket, flow_id: str) -> None:
    if not websocket_authorized(websocket):
        await websocket.close(code=4401, reason="missing or invalid API key")
        return
    try:
        m = manager(websocket.app)
        m.get(flow_id)
    except ChsError as exc:
        await websocket.accept()
        await websocket.send_json({"event": "error", "error": exc.to_dict()})
        await websocket.close(code=4404)
        return
    await websocket.accept()
    admin = is_admin(websocket)
    watched: set[str] = set()
    watch_all = False
    out: asyncio.Queue = asyncio.Queue()  # everything sent goes through here, so one task does the sending

    class _Out:
        @staticmethod
        async def send_json(payload: dict[str, Any]) -> None:
            out.put_nowait(payload)

    reply = _Out()
    with m.hubs[flow_id].subscribe(None) as queue:
        async def forward() -> None:
            while True:
                event = await queue.get()
                if watch_all or event.get("run") in watched:
                    out.put_nowait(event)

        async def send() -> None:
            while True:
                await websocket.send_json(await out.get())

        sender = asyncio.create_task(send())
        forwarder = asyncio.create_task(forward())
        try:
            await reply.send_json({"event": "hello", "flow": await m.info(flow_id)})
            while True:
                try:
                    msg = await websocket.receive_json()
                except (ValueError, KeyError):
                    await reply.send_json({"event": "error", "error": {"code": "invalid_request",
                                                                           "message": "send JSON objects"}})
                    continue
                if not isinstance(msg, dict):
                    continue
                op, ref = msg.get("op"), msg.get("ref", msg.get("id"))
                try:
                    if op == "ping":
                        await reply.send_json({"event": "pong", "ref": ref})
                    elif op == "watch":
                        run_id = msg.get("run")
                        if run_id is None:
                            watch_all = True
                            await reply.send_json({"event": "watching", "runs": m.list_runs(flow_id, 20),
                                                       "ref": ref})
                        else:
                            run = m.get_run(flow_id, run_id)
                            watched.add(run_id)
                            await reply.send_json({"event": "snapshot", "run": public_run(run), "ref": ref})
                    elif op == "start":
                        run = await m.start_run(flow_id, msg.get("request") or {}, auto_start=msg.get("auto_start"),
                                                may_auto_start=admin)
                        watched.add(run.id)
                        await reply.send_json({"event": "accepted", "run": public_run(run), "ref": ref})
                    elif op in ("cancel", "resume", "rerun"):
                        run_id = msg.get("run") or ""
                        if op == "cancel":
                            run = await m.cancel(flow_id, run_id)
                        elif op == "resume":
                            run = await m.resume(flow_id, run_id, auto_start=msg.get("auto_start"), may_auto_start=admin)
                        else:
                            run = await m.rerun(flow_id, run_id, msg.get("from"), auto_start=msg.get("auto_start"),
                                                may_auto_start=admin)
                        watched.add(run.id)
                        await reply.send_json({"event": "accepted", "op": op, "run": public_run(run), "ref": ref})
                    else:
                        raise InputError(f"unknown op {op!r}: use start, watch, cancel, resume, rerun or ping")
                except ChsError as exc:
                    await reply.send_json({"event": "error", "error": exc.to_dict(), "ref": ref})
        except WebSocketDisconnect:
            pass
        except Exception:  # noqa: BLE001
            log.exception("flow socket failed")
        finally:
            forwarder.cancel()
            sender.cancel()
            for task in (forwarder, sender):
                with contextlib.suppress(BaseException):
                    await task


# ---------------------------------------------------------------------------- pages


@router.get("/flows/{flow_id}/app", include_in_schema=False)
async def flow_page(request: Request, flow_id: str):
    flows = getattr(request.app.state, "flows", None)
    flow = flows.flows.get(flow_id) if flows is not None else None
    page = flow.page() if flow is not None else None
    if page is None or not page.is_file():
        return RedirectResponse("/")
    return FileResponse(page, headers=_NO_CACHE)


@router.get("/flows/{flow_id}", include_in_schema=False)
async def flow_page_short(flow_id: str):
    return RedirectResponse(f"/flows/{flow_id}/app")

