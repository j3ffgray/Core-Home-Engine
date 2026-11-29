"""The flow manager: which flows exist, whether each is switched on, and their runs.

Flows are switched on and off like services, and the switch is remembered in ``<data_dir>/flows.json``
(on by default). A flow that is on reports one of:

* ``ready``: every service it requires is running;
* ``blocked``: some required service is off (``blocked_by`` names them). Runs are refused with 503
  ``flow_blocked`` unless ``auto_start`` (in the request or ``CHS_FLOWS_AUTO_START``) asks the manager to
  switch the services on first;
* ``running``: a run is going.

Flows talk to services only through ``CoreClient``: in-process through CORE's own ASGI app, or, with
``CHS_FLOWS_REMOTE_CORE``, to another CORE over the LAN. In-process requests carry
``app.state.core_internal_token`` in their ASGI scope (``scope["chs.internal"]``), where nothing from outside
the process can put it; ``chs_server.auth`` gives them API-key rights, never admin.

``auto_start`` is decided by the API: only an admin caller (or ``CHS_FLOWS_AUTO_START=true``) may have a run
switch services on, and the manager then does it with the service manager directly.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import secrets
import shutil
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from ..errors import ChsError, InputError, QueueFullError
from .base import ACTIVE, UPLOAD_SCHEME, Flow, FlowHub, FlowRun, FlowRunner, PlanError, descendants, new_run_id
from .client import CoreClient, CoreError, decode_data_url
from .settings import FlowSettings

log = logging.getLogger("chs_server.flows")

# Flow packages under chs_server/flows/, each with flow.py defining FLOW (a Flow subclass).
FLOW_PACKAGES = ("animate_character",)


class FlowNotFound(ChsError):
    status_code = 404
    code = "flow_not_found"


class RunNotFound(ChsError):
    status_code = 404
    code = "run_not_found"


class FlowStopped(ChsError):
    status_code = 503
    code = "flow_stopped"


class RunBusy(ChsError):
    status_code = 409
    code = "run_active"


class AutoStartRefused(ChsError):
    status_code = 403
    code = "admin_required"


class FlowBlocked(ChsError):
    status_code = 503
    code = "flow_blocked"

    def __init__(self, message: str, services: list[str], missing: list[str] | None = None) -> None:
        super().__init__(message)
        self.services = services
        self.missing = missing or []

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "services": self.services, "not_installed": self.missing}


def _load_flow_classes() -> list[type[Flow]]:
    found = []
    for name in FLOW_PACKAGES:
        try:
            module = importlib.import_module(f"{__package__}.{name}.flow")
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.startswith(f"{__package__}.{name}"):
                continue
            raise
        found.append(module.FLOW)
    return found


def validation_message(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'request'}: {e['msg']}" for e in exc.errors())


class FlowManager:
    def __init__(self, app, settings, services, flows: list[type[Flow] | Flow] | None = None) -> None:
        self.app = app
        self.settings = settings
        self.services = services
        self.flow_settings = FlowSettings()
        self.dir = self.flow_settings.flows_dir(settings.data_dir)
        self.state_file = Path(settings.data_dir) / "flows.json"
        self.internal_token = getattr(app.state, "core_internal_token", None) or secrets.token_urlsafe(32)
        self.flows: dict[str, Flow] = {}
        self.enabled: dict[str, bool] = {}
        self.hubs: dict[str, FlowHub] = {}
        self.runs: dict[str, dict[str, FlowRun]] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.client: CoreClient | None = None
        self.shutting_down = False
        self.started_at: float | None = None
        self._remote_states: tuple[float, dict[str, dict[str, Any]]] | None = None
        for flow in (flows if flows is not None else _load_flow_classes()):
            self.register(flow)

    def register(self, flow: type[Flow] | Flow) -> Flow:
        if isinstance(flow, type):
            flow_settings = flow.Settings() if hasattr(flow, "Settings") else None
            flow = flow(flow_settings)
        self.flows[flow.id] = flow
        self.hubs.setdefault(flow.id, FlowHub())
        self.runs.setdefault(flow.id, {})
        return flow

    # -- persistence --------------------------------------------------------

    def _saved(self) -> dict[str, bool]:
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            return {k: bool(v.get("enabled")) for k, v in data.get("flows", {}).items() if isinstance(v, dict)}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, AttributeError) as exc:
            log.warning("ignoring unreadable %s: %s", self.state_file, exc)
            return {}

    def _save(self) -> None:
        payload = {"flows": {fid: {"enabled": self.enabled.get(fid, True)} for fid in self.flows},
                   "updated_at": time.time()}
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_file)
        except OSError as exc:
            log.warning("could not save %s: %s", self.state_file, exc)

    def _load_runs(self, flow_id: str) -> None:
        folder = self.dir / flow_id
        if not folder.is_dir():
            return
        for path in folder.glob("*/run.json"):
            try:
                run = FlowRun.from_json(json.loads(path.read_text(encoding="utf-8")), path.parent)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                log.warning("ignoring unreadable %s: %s", path, exc)
                continue
            if run.status in ACTIVE:  # the server stopped under it
                for st in run.steps.values():
                    if st.status in ("queued", "running", "pending"):
                        st.status = "cancelled" if st.status == "pending" else "failed"
                        st.error = {"code": "server_restarted", "message": "the server stopped during this step"}
                run.status, run.finished, run.stage = "failed", run.finished or time.time(), None
                run.error = {"code": "server_restarted", "message": "the server stopped during this run; resume it"}
                run.save()
            self.runs[flow_id][run.id] = run

    # -- lifecycle ----------------------------------------------------------

    # Tests only, until chs_server.auth accepts the internal token: also send the configured API key in-process.
    send_api_key_in_process = False

    def make_client(self) -> CoreClient:
        fs = self.flow_settings
        if fs.remote_core:
            return CoreClient(base_url=fs.remote_core, api_key=fs.remote_api_key, admin_key=fs.remote_admin_key)
        api_key = getattr(self.settings, "api_key", None) if self.send_api_key_in_process else None
        return CoreClient(app=self.app, internal_token=self.internal_token, api_key=api_key)

    async def startup(self) -> None:
        self.started_at = time.time()
        if not getattr(self.app.state, "core_internal_token", None):
            self.app.state.core_internal_token = self.internal_token
        self.internal_token = self.app.state.core_internal_token
        saved = self._saved()
        for fid in self.flows:
            self.enabled[fid] = saved.get(fid, True)
            self._load_runs(fid)
        self.client = self.make_client()
        log.info("flows: %s%s", ", ".join(f"{f} ({'on' if self.enabled[f] else 'off'})" for f in self.flows) or "none",
                 f"; services from {self.flow_settings.remote_core}" if self.flow_settings.remote_core else "")

    async def shutdown(self) -> None:
        self.shutting_down = True
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=15)
        if self.client is not None:
            await self.client.aclose()

    # -- switches -----------------------------------------------------------

    def get(self, flow_id: str) -> Flow:
        try:
            return self.flows[flow_id]
        except KeyError:
            raise FlowNotFound(f"no flow named {flow_id!r}") from None

    async def set_enabled(self, flow_id: str, enabled: bool) -> dict[str, Any]:
        self.get(flow_id)
        self.enabled[flow_id] = enabled
        self._save()
        if not enabled:
            for run in list(self.runs[flow_id].values()):
                if run.active:
                    await self.cancel(flow_id, run.id)
        log.info("flow %s switched %s", flow_id, "on" if enabled else "off")
        return await self.info(flow_id)

    # -- health -------------------------------------------------------------

    async def service_states(self) -> dict[str, dict[str, Any]]:
        """``{service id: {state, enabled, health, summary, name}}`` of the CORE the flows use."""
        if not self.flow_settings.remote_core:
            return {sid: s.info(full=False) for sid, s in self.services.services.items()}
        cached = self._remote_states
        if cached and time.monotonic() - cached[0] < 2.0:
            return cached[1]
        try:
            data = await self.client.services()
            states = {s["id"]: s for s in data.get("services", [])}
        except CoreError as exc:
            log.warning("can't read the services of %s: %s", self.flow_settings.remote_core, exc.message)
            states = {}
        self._remote_states = (time.monotonic(), states)
        return states

    @staticmethod
    def _off(services: list[str] | set[str], states: dict[str, dict[str, Any]]) -> list[str]:
        return sorted(s for s in services if states.get(s, {}).get("state") != "running")

    async def info(self, flow_id: str, states: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        flow = self.get(flow_id)
        states = states if states is not None else await self.service_states()
        blocked = self._off(flow.requires, states)
        optional_off = self._off(flow.optional, states)
        runs = sorted(self.runs[flow_id].values(), key=lambda r: r.created, reverse=True)
        active = [r for r in runs if r.active]
        enabled = self.enabled.get(flow_id, True)
        if not enabled:
            state, health, summary = "off", "off", "switched off"
        elif active:
            r = active[0]
            going = [st.label or st.name for st in r.steps.values() if st.status in ("queued", "running")]
            state, health = "running", "busy"
            summary = f"{len(active)} run{'s' if len(active) > 1 else ''} going" + (f" · {', '.join(going)}" if going else
                                                                                   f" · {r.stage}" if r.stage else "")
        elif blocked:
            missing = [s for s in blocked if s not in states]
            state, health = "blocked", "warn"
            summary = "needs " + ", ".join(states.get(s, {}).get("name") or s for s in blocked) + \
                      (" (not installed)" if missing and len(missing) == len(blocked) else " switched on")
        else:
            state, health = "ready", "ok"
            summary = "ready" + (f" · {', '.join(optional_off)} off" if optional_off else "")
        last = runs[0].summary() if runs else None
        return {
            "id": flow.id, "name": flow.name, "description": flow.description, "kind": "flow",
            "enabled": enabled, "state": state, "health": health, "summary": summary,
            "requires": sorted(flow.requires), "optional": sorted(flow.optional),
            "blocked_by": blocked, "optional_off": optional_off,
            "services": {s: {"state": states.get(s, {}).get("state", "missing"),
                             "health": states.get(s, {}).get("health", "off"),
                             "name": states.get(s, {}).get("name", s)} for s in sorted(flow.services())},
            "ui": f"/flows/{flow.id}/app" if flow.ui else None,
            "runs": {"total": len(runs), "active": [r.id for r in active]},
            "last_run": last,
            "auto_start": self.flow_settings.auto_start,
            "remote_core": self.flow_settings.remote_core,
            "endpoints": endpoints(flow.id),
        }

    async def list_flows(self) -> list[dict[str, Any]]:
        states = await self.service_states()
        return [await self.info(fid, states) for fid in self.flows]

    # -- planning -----------------------------------------------------------

    def parse(self, flow: Flow, data: dict[str, Any] | BaseModel) -> BaseModel:
        try:
            return flow.parse(data)
        except ValidationError as exc:
            raise InputError(validation_message(exc)) from None

    def plan_steps(self, flow: Flow, request: BaseModel):
        try:
            return flow.checked_plan(request)
        except PlanError as exc:
            raise InputError(str(exc)) from None
        except ValueError as exc:
            raise InputError(str(exc)) from None

    async def dry_run(self, flow_id: str, data: dict[str, Any]) -> dict[str, Any]:
        flow = self.get(flow_id)
        request = self.parse(flow, data)
        steps = self.plan_steps(flow, request)
        states = await self.service_states()
        needed = sorted({s.service for s in steps} | set(flow.requires))
        off = self._off(needed, states)
        auto = bool(getattr(request, "auto_start", False)) or self.flow_settings.auto_start
        return {
            "flow": flow_id, "steps": [s.describe() for s in steps], "services": needed, "off": off,
            "not_installed": [s for s in off if s not in states], "auto_start": auto,
            "would_start": off if auto and all(s in states for s in off) else [],
            "runnable": self.enabled.get(flow_id, True) and (not off or (auto and all(s in states for s in off))),
            "enabled": self.enabled.get(flow_id, True),
            "request": request.model_dump(mode="json"),
        }

    async def _check_services(self, flow: Flow, services: set[str], auto: bool, allowed: bool = True) -> list[str]:
        """The services to switch on first. FlowBlocked (503) when some are off and auto_start wasn't asked for;
        AutoStartRefused (403) when it was, by a caller who may not switch services on."""
        states = await self.service_states()
        off = self._off(services | set(flow.requires), states)
        if not off:
            return []
        missing = [s for s in off if s not in states]
        names = ", ".join(off)
        if missing:
            raise FlowBlocked(f"{flow.name} needs {', '.join(missing)}, which this CORE doesn't have", off, missing)
        if not auto:
            raise FlowBlocked(f"{flow.name} needs {names} switched on (or send auto_start: true)", off)
        if not allowed:
            raise AutoStartRefused(f"{flow.name} needs {names} switched on, and only an admin may have a run switch "
                                   "services on (send the admin key, or set CHS_FLOWS_AUTO_START=true)")
        return off

    # -- runs ---------------------------------------------------------------

    def get_run(self, flow_id: str, run_id: str) -> FlowRun:
        self.get(flow_id)
        try:
            return self.runs[flow_id][run_id]
        except KeyError:
            raise RunNotFound(f"flow {flow_id} has no run {run_id!r}") from None

    def list_runs(self, flow_id: str, limit: int = 50) -> list[dict[str, Any]]:
        self.get(flow_id)
        runs = sorted(self.runs[flow_id].values(), key=lambda r: r.created, reverse=True)
        return [r.summary() for r in runs[:limit]]

    def _require_on(self, flow: Flow) -> None:
        if not self.enabled.get(flow.id, True):
            raise FlowStopped(f"the {flow.name} flow is switched off")
        if self.shutting_down:
            raise FlowStopped("the server is shutting down")

    def _check_capacity(self) -> None:
        active = sum(1 for runs in self.runs.values() for r in runs.values() if r.active)
        if active >= max(1, self.flow_settings.max_active):
            raise QueueFullError(f"{active} flow runs are going; the limit is {self.flow_settings.max_active} "
                                 "(CHS_FLOWS_MAX_ACTIVE). Try again when one is done")

    def _take_uploads(self, flow: Flow, data: dict[str, Any],
                      files: dict[str, tuple[str, bytes, str]] | None) -> tuple[dict[str, Any], dict[str, tuple[str, bytes, str]]]:
        """Pull uploaded files out of the request: form files, and data: URLs / base64 at the flow's upload paths.
        Returns the request with ``run://<name>`` in their place, and {name: (path, bytes, mime)}."""
        data = json.loads(json.dumps(data))  # a deep copy
        paths: dict[str, str] = dict(getattr(flow, "form_files", {}))
        found: dict[str, tuple[str, bytes, str]] = {}
        for field_name, (filename, content, mime) in (files or {}).items():
            if field_name not in paths:
                raise InputError(f"unexpected file field {field_name!r}; this flow takes {', '.join(paths) or 'no files'}")
            found[field_name] = (filename, content, mime)
        for field_name, path in paths.items():
            if field_name in found:
                continue
            *parents, leaf = path.split(".")
            node = data
            for p in parents:
                node = node.get(p) if isinstance(node, dict) else None
            value = node.get(leaf) if isinstance(node, dict) else None
            if not isinstance(value, str) or value.startswith((UPLOAD_SCHEME, "core://", "http://", "https://")):
                continue
            if value.startswith("data:"):
                try:
                    content = decode_data_url(value)
                except CoreError as exc:
                    raise InputError(f"{path}: {exc.message}") from None
                mime = value[5:].split(",", 1)[0].split(";")[0] or "application/octet-stream"
            elif field_name == "glb" and len(value) > 64:  # plain base64, as the rig service takes it
                import base64
                import binascii

                try:
                    content = base64.b64decode(value, validate=False)
                except (binascii.Error, ValueError):
                    raise InputError(f"{path} must be base64, a data: URL or a URI") from None
                mime = "model/gltf-binary"
            else:
                continue
            found[field_name] = (field_name, content, mime)
        refs: dict[str, tuple[str, bytes, str]] = {}
        for field_name, (filename, content, mime) in found.items():
            ext = {"model/gltf-binary": ".glb", "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
                   "application/json": ".json"}.get(mime) or Path(filename or "").suffix or ".bin"
            name = f"{field_name}{ext}"
            *parents, leaf = paths[field_name].split(".")
            node = data
            for p in parents:
                node = node.setdefault(p, {})
                if not isinstance(node, dict):
                    raise InputError(f"request.{p} must be an object")
            node[leaf] = UPLOAD_SCHEME + name
            refs[name] = (paths[field_name], content, mime)
        return data, refs

    async def start_run(self, flow_id: str, data: dict[str, Any] | BaseModel, *,
                        auto_start: bool | None = None, may_auto_start: bool = False,
                        files: dict[str, tuple[str, bytes, str]] | None = None) -> FlowRun:
        """Start a run. ``may_auto_start``: the caller is an admin (the API checks). ``files``: form uploads,
        {field: (filename, bytes, mime)}."""
        flow = self.get(flow_id)
        self._require_on(flow)
        if isinstance(data, BaseModel):
            data = data.model_dump(mode="json")
        data, uploads = self._take_uploads(flow, data, files)
        request = self.parse(flow, data)
        if uploads and hasattr(flow, "intake"):
            request = flow.intake(request, {path: content for path, content, _mime in uploads.values()})
        steps = self.plan_steps(flow, request)
        auto = self._auto(request, auto_start)
        to_start = await self._check_services(flow, {s.service for s in steps}, auto,
                                              may_auto_start or self.flow_settings.auto_start)
        self._check_capacity()
        run_id = new_run_id()
        while run_id in self.runs[flow_id]:
            run_id = new_run_id()
        run = FlowRun(id=run_id, flow=flow_id, request=request.model_dump(mode="json"), dir=self.dir / flow_id / run_id)
        if uploads:
            folder = run.dir / "uploads"
            await asyncio.to_thread(folder.mkdir, parents=True, exist_ok=True)
            for name, (path, content, mime) in uploads.items():
                await asyncio.to_thread((folder / name).write_bytes, content)
                run.uploads[name] = {"path": path, "bytes": len(content), "mime": mime, "first": None}
        self.runs[flow_id][run.id] = run
        self._spawn(flow, run, request, to_start)
        self._prune(flow_id)
        flow.log.info("run %s queued: %s", run.id, " → ".join(s.name for s in steps))
        return run

    def _auto(self, request: BaseModel, auto_start: bool | None) -> bool:
        if auto_start is not None:
            return auto_start or self.flow_settings.auto_start
        return bool(getattr(request, "auto_start", False)) or self.flow_settings.auto_start

    def _spawn(self, flow: Flow, run: FlowRun, request: BaseModel, to_start: list[str]) -> None:
        runner = FlowRunner(flow, run, request, self.client, self.hubs[flow.id],
                            step_timeout=self.flow_settings.step_timeout_s, wait_for_service=self.wait_for_service,
                            is_shutting_down=lambda: self.shutting_down)
        run.status, run.finished = "queued", None
        run.save()
        runner.publish_run()
        task = asyncio.create_task(self._execute(runner, to_start), name=f"flow-run-{run.id}")
        self.tasks[run.id] = task
        task.add_done_callback(lambda _t, rid=run.id: self.tasks.pop(rid, None))

    async def _execute(self, runner: FlowRunner, to_start: list[str]) -> None:
        run = runner.run
        try:
            if to_start:
                run.status, run.stage = "running", "starting services"
                run.started = run.started or time.time()
                runner.publish_run()
                for sid in to_start:
                    try:
                        await self.start_service(sid)
                    except CoreError as exc:
                        runner._finish("failed", {"code": "service_start_failed", "service": sid,
                                                  "message": f"couldn't switch {sid} on: {exc.message}"})
                        return
                    if sid not in run.services_started:
                        run.services_started.append(sid)
                run.stage = None
            await runner.execute()
        except asyncio.CancelledError:
            if run.active:
                runner._finish("failed" if self.shutting_down else "cancelled",
                               {"code": "server_stopped" if self.shutting_down else "cancelled",
                                "message": "the run was stopped before it began"})
        except Exception as exc:  # noqa: BLE001
            log.exception("flow run %s crashed", run.id)
            runner._finish("failed", {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"})

    async def start_service(self, service_id: str) -> None:
        """Switch a service on for a run whose auto_start the API allowed (an admin caller, or the setting).
        This CORE: the service manager directly. Another CORE: its API, with CHS_FLOWS_REMOTE_ADMIN_KEY."""
        if self.flow_settings.remote_core:
            info = await self.client.start_service(service_id, wait=True)
        else:
            service = await self.services.set_enabled(service_id, True, wait=True)
            info = service.info(full=False)
        if info.get("state") != "running":
            raise CoreError(info.get("error") or f"{service_id} is {info.get('state')}", code="service_start_failed",
                            service=service_id)
        self._remote_states = None

    async def wait_for_service(self, service_id: str) -> bool:
        """After a 503 or a recycled worker: wait while the service restarts; True once it runs again."""
        deadline = time.monotonic() + self.flow_settings.service_start_timeout_s
        stopped_since: float | None = None
        while time.monotonic() < deadline:
            self._remote_states = None
            info = (await self.service_states()).get(service_id)
            if info is None:
                return False
            state = info.get("state")
            if state == "running":
                return True
            if state in ("stopped", "error"):
                # a restart passes through "stopped" for a moment; a service switched off stays there
                if not info.get("enabled") or state == "error":
                    return False
                stopped_since = stopped_since or time.monotonic()
                if time.monotonic() - stopped_since > 5:
                    return False
            await asyncio.sleep(0.25)
        return False

    async def resume(self, flow_id: str, run_id: str, *, auto_start: bool | None = None,
                     may_auto_start: bool = False) -> FlowRun:
        flow = self.get(flow_id)
        self._require_on(flow)
        run = self.get_run(flow_id, run_id)
        if run.active:
            raise RunBusy(f"run {run_id} is still {run.status}")
        if run.status == "done":
            raise RunBusy(f"run {run_id} is done; use rerun?from=<step> to redo part of it")
        return await self._again(flow, run, set(), auto_start, may_auto_start)

    async def rerun(self, flow_id: str, run_id: str, from_step: str | None, *,
                    auto_start: bool | None = None, may_auto_start: bool = False) -> FlowRun:
        flow = self.get(flow_id)
        self._require_on(flow)
        run = self.get_run(flow_id, run_id)
        if run.active:
            raise RunBusy(f"run {run_id} is still {run.status}")
        request = self.parse(flow, run.request)
        steps = self.plan_steps(flow, request)
        names = [s.name for s in steps]
        if from_step is None:
            redo = set(names)
        elif from_step not in names:
            raise InputError(f"run {run_id} has no step {from_step!r}; its steps are {', '.join(names)}")
        else:
            redo = {from_step} | descendants(steps, from_step)
        return await self._again(flow, run, redo, auto_start, may_auto_start)

    async def _again(self, flow: Flow, run: FlowRun, redo: set[str], auto_start: bool | None,
                     may_auto_start: bool = False) -> FlowRun:
        request = self.parse(flow, run.request)
        steps = self.plan_steps(flow, request)
        for name in redo:
            if name in run.steps:
                run.steps[name].reset()
        todo = {s.service for s in steps if run.steps.get(s.name) is None or run.steps[s.name].status != "done"}
        to_start = await self._check_services(flow, todo, self._auto(request, auto_start),
                                              may_auto_start or self.flow_settings.auto_start)
        self._check_capacity()
        run.error, run.outputs = None, {}
        self._spawn(flow, run, request, to_start)
        flow.log.info("run %s again: %s", run.id, ", ".join(sorted(redo)) if redo else "the steps that didn't finish")
        return run

    async def cancel(self, flow_id: str, run_id: str) -> FlowRun:
        run = self.get_run(flow_id, run_id)
        task = self.tasks.get(run_id)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.wait([task], timeout=15)
        return run

    async def delete(self, flow_id: str, run_id: str) -> None:
        run = self.get_run(flow_id, run_id)
        if run.active:
            raise RunBusy(f"run {run_id} is still {run.status}; cancel it first")
        del self.runs[flow_id][run_id]
        if run.dir is not None:
            await asyncio.to_thread(shutil.rmtree, run.dir, True)

    def run_file(self, flow_id: str, run_id: str, name: str) -> Path:
        run = self.get_run(flow_id, run_id)
        if run.dir is not None and (name == "run.json" or name in run.outputs):
            path = run.dir / name
            if path.is_file():
                return path
        raise RunNotFound(f"run {run_id} has no {name}; it has {', '.join(run.outputs) or 'no files yet'}")

    def _prune(self, flow_id: str) -> None:
        keep = max(1, self.flow_settings.keep_runs)
        runs = sorted(self.runs[flow_id].values(), key=lambda r: r.created, reverse=True)
        for run in [r for r in runs if not r.active][keep:]:
            self.runs[flow_id].pop(run.id, None)
            if run.dir is not None:
                shutil.rmtree(run.dir, ignore_errors=True)

    # -- logs ---------------------------------------------------------------

    def log_prefixes(self, flow_id: str) -> tuple[str, ...]:
        self.get(flow_id)
        return (f"chs_server.flows.{flow_id}",)


def endpoints(flow_id: str) -> list[dict[str, str]]:
    base = f"/v1/flows/{flow_id}"
    return [
        {"method": "POST", "path": f"{base}/runs", "about": "start a run (JSON request; see /schema)"},
        {"method": "POST", "path": f"{base}/runs/form", "about": "start a run with an uploaded GLB or image (multipart)"},
        {"method": "POST", "path": f"{base}/plan", "about": "dry run: the steps and services a request needs"},
        {"method": "GET", "path": f"{base}/schema", "about": "the request's JSON Schema"},
        {"method": "GET", "path": f"{base}/runs", "about": "recent runs"},
        {"method": "GET", "path": f"{base}/runs/{{run}}", "about": "one run: steps, their jobs, outputs"},
        {"method": "GET", "path": f"{base}/runs/{{run}}/{{file}}", "about": "a final file (animated.glb, …)"},
        {"method": "POST", "path": f"{base}/runs/{{run}}/resume", "about": "carry on a failed run, reusing finished steps"},
        {"method": "POST", "path": f"{base}/runs/{{run}}/rerun?from=<step>", "about": "redo a step and what follows"},
        {"method": "POST", "path": f"{base}/runs/{{run}}/cancel", "about": "cancel a run and its jobs"},
        {"method": "WS", "path": f"{base}/ws", "about": "start and watch runs; step events carry each job's events"},
        {"method": "POST", "path": f"{base}/start", "about": "switch the flow on (admin)"},
        {"method": "POST", "path": f"{base}/stop", "about": "switch the flow off (admin)"},
    ]

