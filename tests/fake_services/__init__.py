"""Small fake job services that speak the shared job contract, for testing flows without models.

``FakeEngine`` keeps jobs in memory and runs each one as an asyncio task: queued -> running (stage ``work``,
progress 0.5) -> done, writing the files its spec names. ``job_router`` exposes it at ``/v1/<id>/...`` like
``chs_server.jobs.job_router`` does (schema, jobs, form, files, cancel, delete, ws). ``legacy=True`` makes a
mesh/rig-style service: no ``uris`` in its job JSON, no hub and no socket.

File inputs (``core://<service>/jobs/<job>/<file>``) are resolved against the other fake engines, so a flow that
passes a wrong reference fails the way it would against the real services (``input_not_found``).
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

from fastapi import APIRouter, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response

from chs_server.errors import ChsError
from chs_server.services import Service, ServiceStopped

TERMINAL = ("done", "failed", "cancelled")
_ids = itertools.count(1)


def tiny_glb(skinned: bool = False) -> bytes:
    doc: dict[str, Any] = {"asset": {"version": "2.0"}, "nodes": [{"name": "root"}], "scenes": [{"nodes": [0]}]}
    if skinned:
        doc["skins"] = [{"joints": [0]}]
    raw = json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    total = 12 + 8 + len(raw)
    import struct

    return struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(raw), 0x4E4F534A) + raw


@dataclass
class Spec:
    """How one fake service behaves."""

    files: dict[str, bytes | Callable[[dict], bytes]] = field(default_factory=lambda: {"out.bin": b"x"})
    delay: float = 0.05
    fail: Callable[[dict, int], dict | None] | None = None  # (params, n-th job) -> error or None
    inputs: tuple[str, ...] = ()  # params that are file references to resolve
    legacy: bool = False
    hub: bool = True
    reject: Callable[[dict, int], tuple[int, dict] | None] | None = None  # refuse a submit: (status, error)


class FakeHub:
    def __init__(self) -> None:
        self.subs: dict[str, list[asyncio.Queue]] = {}

    def subscribe(self, job_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self.subs.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        if q in self.subs.get(job_id, []):
            self.subs[job_id].remove(q)

    def publish(self, event: dict) -> None:
        for q in list(self.subs.get(event["job"], [])):
            q.put_nowait(event)


class FakeEngine:
    def __init__(self, app, service: str, spec: Spec) -> None:
        self.app = app
        self.service = service
        self.spec = spec
        self.jobs: dict[str, dict[str, Any]] = {}
        self.data: dict[str, dict[str, bytes]] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.submitted: list[dict[str, Any]] = []
        self.timeline: list[tuple[str, str, float]] = []  # (job, "start"|"end", t)
        self.hub = FakeHub() if spec.hub and not spec.legacy else None
        self.count = 0

    # what chs_server.jobs.resolve_input reads for core:// inputs (the real mesh and rig engines have both)
    def job_dir(self, job_id):
        import tempfile
        from pathlib import Path

        if not hasattr(self, "_root"):
            self._root = Path(tempfile.mkdtemp(prefix=f"fake-{self.service}-"))
        job_id = job_id if isinstance(job_id, str) else job_id.id
        d = self._root / job_id
        d.mkdir(parents=True, exist_ok=True)
        for name, data in self.data.get(job_id, {}).items():
            if not (d / name).exists():
                (d / name).write_bytes(data)
        return d

    def get(self, job_id: str):
        from types import SimpleNamespace

        if job_id not in self.jobs:
            from chs_server.errors import ChsError as _E

            err = _E(f"no job {job_id}")
            err.status_code, err.code = 404, "job_not_found"
            raise err
        job = self.jobs[job_id]
        return SimpleNamespace(id=job_id, status=job["status"], files=list(job["files"]))

    def public(self, job: dict) -> dict:
        out = dict(job)
        base = f"/v1/{self.service}/jobs/{job['id']}"
        out["urls"] = {f: f"{base}/{f}" for f in job["files"]}
        if not self.spec.legacy:
            out["uris"] = {f: f"core://{self.service}/jobs/{job['id']}/{f}" for f in job["files"]}
            out["input_uris"] = {n: f"core://{self.service}/jobs/{job['id']}/{p}" for n, p in job.get("inputs", {}).items()}
            out["service"] = self.service
        else:
            out.pop("uris", None)
        return out

    def _emit(self, job: dict, event: str, **extra) -> None:
        if self.hub is not None:
            self.hub.publish({"event": event, "service": self.service, "job": job["id"], "stage": job["stage"],
                              "progress": job["progress"], **extra})

    def submit(self, params: dict, uploads: dict | None = None) -> dict:
        self.count += 1
        if self.spec.reject is not None:
            refused = self.spec.reject(params, self.count)
            if refused:
                status, err = refused
                raise FakeRefusal(status, err)
        job_id = f"{self.service[:3]}{next(_ids):04d}"
        job = {"id": job_id, "status": "queued", "stage": None, "progress": 0.0, "files": [], "error": None,
               "params": params, "created": time.time(), "n": self.count}
        self.jobs[job_id] = job
        self.data[job_id] = {}
        self.uploads = getattr(self, "uploads", [])
        self.uploads.append({k: v[1] for k, v in (uploads or {}).items()})
        if uploads and not self.spec.legacy:  # like the new jobs.py: the service's own copy, addressable
            job["inputs"] = {}
            for name, (filename, content) in uploads.items():
                stored = f"in/{name}{('.' + filename.rsplit('.', 1)[-1]) if '.' in filename else ''}"
                self.data[job_id][stored] = content
                job["inputs"][name] = stored
        self.submitted.append(params)
        self.tasks[job_id] = asyncio.create_task(self._run(job))
        return self.public(job)

    def resolve(self, ref: str) -> bytes:
        if ref.startswith("data:"):
            return base64.b64decode(ref.split(",", 1)[1])
        if ref.startswith("core://"):
            service, _jobs, job_id, file = ref[len("core://"):].split("/", 3)
            engine = getattr(self.app.state, service, None)
            if engine is None or job_id not in engine.data or file not in engine.data[job_id]:
                raise KeyError(ref)
            return engine.data[job_id][file]
        if len(ref) > 100:  # plain base64 (the rig service's glb)
            return base64.b64decode(ref)
        raise KeyError(ref)

    async def _run(self, job: dict) -> None:
        try:
            await asyncio.sleep(0.01)
            job["status"], job["stage"], job["started"] = "running", "work", time.time()
            self.timeline.append((job["id"], "start", time.time()))
            self._emit(job, "started")
            params = job["params"]
            for name in self.spec.inputs:
                if name in params and params[name] is not None and name not in job.get("inputs", {}):
                    try:
                        self.resolve(params[name])
                    except (KeyError, ValueError) as exc:
                        return self._finish(job, "failed", {"code": "input_not_found", "message": f"{name}: {exc}"})
            await asyncio.sleep(self.spec.delay / 2)
            job["progress"] = 0.5
            self._emit(job, "progress")
            await asyncio.sleep(self.spec.delay / 2)
            if self.spec.fail is not None:
                err = self.spec.fail(params, job["n"])
                if err:
                    return self._finish(job, "failed", err)
            for name, content in self.spec.files.items():
                self.data[job["id"]][name] = content(params) if callable(content) else content
                job["files"].append(name)
            self._finish(job, "done", None)
        except asyncio.CancelledError:
            if job["status"] not in TERMINAL:
                self._finish(job, "cancelled", {"code": "cancelled", "message": "cancelled"})

    def _finish(self, job: dict, status: str, error: dict | None) -> None:
        job["status"], job["error"], job["finished"] = status, error, time.time()
        if status == "done":
            job["progress"] = 1.0
        self.timeline.append((job["id"], "end", time.time()))
        pub = self.public(job)
        self._emit(job, status, files=pub["files"], urls=pub["urls"], uris=pub.get("uris"), error=error)

    async def cancel(self, job_id: str) -> dict:
        task = self.tasks.get(job_id)
        if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if self.jobs[job_id]["status"] not in TERMINAL:  # cancelled before it began
            self._finish(self.jobs[job_id], "cancelled", {"code": "cancelled", "message": "cancelled"})
        return self.public(self.jobs[job_id])

    async def stop(self) -> None:
        """Like chs_server.jobs: unfinished jobs fail with service_stopped."""
        for job in self.jobs.values():
            if job["status"] not in TERMINAL:
                self._finish(job, "failed", {"code": "service_stopped", "message": f"{self.service} was switched off"})
        for task in self.tasks.values():
            task.cancel()
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)


class FakeRefusal(Exception):
    def __init__(self, status: int, error: dict) -> None:
        super().__init__(error.get("message"))
        self.status, self.error = status, error


def job_router(service: str, spec: Spec) -> APIRouter:
    r = APIRouter(prefix=f"/v1/{service}")

    def engine(app) -> FakeEngine:
        e = getattr(app.state, service, None)
        if e is None:
            raise ServiceStopped(f"{service} is switched off")
        return e

    def missing(job_id: str) -> JSONResponse:
        return JSONResponse(status_code=404, content={"error": {"code": "job_not_found", "message": job_id}})

    if not spec.legacy:
        @r.get("/schema")
        async def schema(request: Request):
            return {"service": service, "request": {"type": "object"}, "file_inputs": list(spec.inputs),
                    "outputs": {f: {} for f in spec.files}, "stages": ["work"], "live": False}

    @r.post("/jobs", status_code=202)
    async def submit(request: Request):
        e = engine(request.app)
        try:
            return e.submit(await request.json())
        except FakeRefusal as exc:
            return JSONResponse(status_code=exc.status, content={"error": exc.error})

    if not spec.legacy:
        @r.post("/jobs/form", status_code=202)
        async def submit_form(request: Request):
            e = engine(request.app)
            form = await request.form()
            params = json.loads(form.get("params") or "{}")
            uploads = {}
            for name, value in form.multi_items():
                if hasattr(value, "read"):
                    uploads[name] = (getattr(value, "filename", "") or name, await value.read())
                    params[name] = None
            try:
                job = e.submit(params, uploads)
            except FakeRefusal as exc:
                return JSONResponse(status_code=exc.status, content={"error": exc.error})
            return job

    @r.get("/jobs/{job_id}")
    async def get(request: Request, job_id: str):
        e = engine(request.app)
        if job_id not in e.jobs:
            return missing(job_id)
        return e.public(e.jobs[job_id])

    @r.post("/jobs/{job_id}/cancel")
    async def cancel(request: Request, job_id: str):
        e = engine(request.app)
        if job_id not in e.jobs:
            return missing(job_id)
        return await e.cancel(job_id)

    @r.get("/jobs/{job_id}/{name}")
    async def file(request: Request, job_id: str, name: str):
        e = engine(request.app)
        if job_id not in e.data or name not in e.data[job_id]:
            return missing(f"{job_id}/{name}")
        return Response(e.data[job_id][name], media_type="application/octet-stream")

    if not spec.legacy:
        @r.websocket("/ws")
        async def ws(websocket: WebSocket):
            await websocket.accept()
            e = getattr(websocket.app.state, service, None)
            try:
                msg = await websocket.receive_json()
                job_id = msg.get("job")
                q = e.hub.subscribe(job_id)
                job = e.jobs[job_id]
                if job["status"] in TERMINAL:
                    pub = e.public(job)
                    await websocket.send_json({"event": job["status"], "service": service, "job": job_id,
                                               "files": pub["files"], "uris": pub.get("uris"), "error": job["error"]})
                while True:
                    ev = await q.get()
                    await websocket.send_json(ev)
            except WebSocketDisconnect:
                pass

    return r


def fake_service_class(service: str, spec: Spec, name: str | None = None, enabled: bool = True) -> type[Service]:
    class _Fake(Service):
        id = service
        description = f"fake {service}"
        loggers = ()

        def default_enabled(self) -> bool:
            return enabled

        async def _start(self) -> None:
            self.engine = FakeEngine(self.app, service, spec)
            self.app.state.__setattr__(service, self.engine)

        async def _stop(self) -> None:
            engine = getattr(self.app.state, service, None)
            self.app.state.__setattr__(service, None)
            if engine is not None:
                await engine.stop()

    _Fake.name = name or service
    _Fake.__name__ = f"Fake{service.title()}Service"
    return _Fake


def default_specs() -> dict[str, Spec]:
    return {
        "mesh": Spec(files={"model.glb": lambda p: tiny_glb(False), "input.png": b"png"}, legacy=True),
        "rig": Spec(files={"rigged.glb": lambda p: tiny_glb(True), "rig.json": b"{}"}, legacy=True),
        "bonemap": Spec(files={"bonemap.json": b'{"bones": {}}'}, inputs=("glb", "rig_json")),
        "kimodo": Spec(files={"motion.npz": b"npz", "keys.json": b"[]"}),
        "motionbricks": Spec(files={"motion.npz": b"npz2"}, inputs=("keys",)),
        "retarget": Spec(files={"animated.glb": lambda p: tiny_glb(True), "report.json": b'{"ok": true}'},
                         inputs=("glb", "bonemap", "motion")),
    }


def build_app(specs: dict[str, Spec] | None = None, *, disabled: tuple[str, ...] = (), flows=None) -> FastAPI:
    """A small CORE: the real ServiceManager and FlowManager over fake services, with the real routes."""
    from chs_server.api_services import router as services_router
    from chs_server.config import get_settings
    from chs_server.flows import FlowManager
    from chs_server.flows.api import router as flows_router
    from chs_server.services import ServiceManager

    specs = specs if specs is not None else default_specs()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        app.state.settings = settings
        app.state.shutdown = None
        for sid in specs:
            setattr(app.state, sid, None)
        services = ServiceManager(app, settings, [fake_service_class(sid, spec, enabled=sid not in disabled)(app, settings)
                                                  for sid, spec in specs.items()])
        app.state.services = services
        await services.startup()
        for task in list(services._tasks):
            await task
        manager = FlowManager(app, settings, services, flows=flows)
        app.state.flows = manager
        await manager.startup()
        try:
            yield
        finally:
            await manager.shutdown()
            await services.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(ChsError)
    async def _err(_: Request, exc: ChsError):
        return JSONResponse(status_code=exc.status_code, content={"error": exc.to_dict()})

    app.include_router(services_router)
    app.include_router(flows_router)
    for sid, spec in specs.items():
        app.include_router(job_router(sid, spec))
    return app


# ---------------------------------------------------------------------------- services on the real job API


def real_job_services(specs: dict[str, Spec]):
    """(service class, router) pairs built on chs_server.jobs (JobEngine + job_router), or None without it."""
    try:
        from chs_server import jobs
    except ImportError:
        return None
    from pathlib import Path
    import tempfile

    out = []
    for sid, spec in specs.items():
        class Engine(jobs.JobEngine):
            service_id = sid
            files = {name: "application/octet-stream" for name in spec.files}
            main_file = next(iter(spec.files))
            file_inputs = {name: name for name in spec.inputs}
            optional_inputs = frozenset(spec.inputs)
            outputs = {name: name for name in spec.files}
            stages = ("work",)
            cancel_grace_s = 0.2
            _spec = spec

            def validate(self, params):
                return dict(params)

            async def run(self, ctx):
                self.count = getattr(self, "count", 0) + 1
                self.submitted = getattr(self, "submitted", [])
                self.submitted.append(dict(ctx.params))
                ctx.stage("work", 0.1)
                await asyncio.sleep(self._spec.delay / 2)
                ctx.progress(0.5)
                ctx.check_cancelled()
                await asyncio.sleep(self._spec.delay / 2)
                ctx.check_cancelled()
                if self._spec.fail is not None:
                    err = self._spec.fail(ctx.params, self.count)
                    if err:
                        e = ChsError(err["message"])
                        e.code = err["code"]
                        raise e
                for name, content in self._spec.files.items():
                    ctx.add_file(name).write_bytes(content(ctx.params) if callable(content) else content)

        Engine.__name__ = f"{sid.title()}Engine"

        def make_service(sid=sid, Engine=Engine):
            class _Svc(Service):
                id = sid
                name = sid
                description = f"fake {sid} on the real job API"

                async def _start(self) -> None:
                    engine = Engine(self.settings, self.app, root=Path(tempfile.mkdtemp(prefix=f"real-{sid}-")))
                    await engine.start()
                    setattr(self.app.state, sid, engine)

                async def _stop(self) -> None:
                    engine = getattr(self.app.state, sid, None)
                    setattr(self.app.state, sid, None)
                    if engine is not None:
                        await engine.stop()
            return _Svc

        router = jobs.job_router(sid, lambda conn, sid=sid: getattr(conn.app.state, sid, None))
        out.append((sid, make_service(), router))
    return out


def build_mixed_app(legacy: dict[str, Spec], real: dict[str, Spec]) -> FastAPI:
    """Legacy-style mesh/rig fakes plus services on the real chs_server.jobs API."""
    from chs_server.api_services import router as services_router
    from chs_server.config import get_settings
    from chs_server.flows import FlowManager
    from chs_server.flows.api import router as flows_router
    from chs_server.services import ServiceManager

    built = real_job_services(real)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        app.state.settings = settings
        app.state.shutdown = None
        for sid in [*legacy, *real]:
            setattr(app.state, sid, None)
        services = ServiceManager(app, settings, [
            *[fake_service_class(sid, spec)(app, settings) for sid, spec in legacy.items()],
            *[cls(app, settings) for _sid, cls, _r in built]])
        app.state.services = services
        await services.startup()
        for task in list(services._tasks):
            await task
        manager = FlowManager(app, settings, services)
        app.state.flows = manager
        await manager.startup()
        try:
            yield
        finally:
            await manager.shutdown()
            await services.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(ChsError)
    async def _err(_: Request, exc: ChsError):
        return JSONResponse(status_code=exc.status_code, content={"error": exc.to_dict()})

    app.include_router(services_router)
    app.include_router(flows_router)
    for sid, spec in legacy.items():
        app.include_router(job_router(sid, spec))
    for _sid, _cls, router in built:
        app.include_router(router)
    return app
