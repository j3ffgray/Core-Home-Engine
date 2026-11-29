"""What a flow is, and the runner that carries one out.

A **flow** is a small app that strings services together through their public APIs. It declares the services
it needs (``requires``) and may use (``optional``), a pydantic ``Request`` model, and ``plan(request)``: a pure
function from a request to a list of **steps**. Each step is one job on one service; ``build`` turns the
results so far (a ``RunContext``) into that job's request, and ``after`` names the steps it waits for.

The runner submits every step whose dependencies are done, so independent branches run side by side and
meet where a step waits for both. Results travel between steps as ``core://<service>/jobs/<id>/<file>`` URIs;
only the files a step lists in ``final`` are copied into the run's folder when everything is done.

* A failed step fails the run. Steps that depended on it are skipped, and, when the flow says so
  (``fail_fast``, or ``cancels_siblings()``), the other branches are cancelled, their running jobs too.
* A step whose job died because the service's worker was recycled or the service restarted (``worker_recycled``,
  ``server_restarted``, ``service_stopped``), or whose submit was refused with 503, is tried once more, but
  only when the service is running again (not when someone switched it off).
* Uploaded files live in the run's folder (``uploads/``) and are written ``run://<name>`` in the request.
  A step whose request holds such a reference is submitted as a multipart form with the file attached; once a
  service has a copy it can address (``core://<service>/jobs/<id>/in/<file>``), later steps use that.
* Resuming checks that each reused job still exists; a pruned one is redone, with everything after it.
* ``resume`` runs a failed or cancelled run again, reusing every step that finished; ``rerun(from_step)`` redoes
  one step and everything downstream of it.

Each run lives in ``<flows dir>/<flow>/<run>/``: ``run.json`` (request, plan, step states, outputs) and the final
files. Events go to the flow's hub, for its WebSocket::

    {"event": "run", "flow", "run", "status", "error"?, "outputs"?}
    {"event": "step", "flow", "run", "step", "service", "job", "status", "stage", "progress", "attempt",
     "child": <the job's own event>?}
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, ClassVar

from pydantic import BaseModel

from .client import CoreClient, CoreError, JobFailed, core_uri

RUN_STATES = ("queued", "running", "done", "failed", "cancelled")
ACTIVE = ("queued", "running")
STEP_STATES = ("pending", "queued", "running", "done", "failed", "cancelled", "skipped")
# A job that failed with one of these is tried once more, but only once its service is running again
# (``wait_for_service``): a recycled worker, a restarted server, or a service restarted under the job.
RETRY_CODES = {"worker_recycled", "server_restarted", "service_stopped"}
UPLOAD_SCHEME = "run://"  # a file uploaded with the run, kept in <run dir>/uploads/


# ---------------------------------------------------------------------------- flows and steps


@dataclass
class Step:
    name: str
    service: str
    build: Callable[["RunContext"], dict[str, Any] | Awaitable[dict[str, Any]]]
    after: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)  # files of this step's job that later steps use
    final: dict[str, str] = field(default_factory=dict)  # run file -> job file; "name?" = only if it exists
    label: str | None = None
    branch: str | None = None  # for display: steps of one branch run in sequence
    timeout: float | None = None

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "service": self.service, "after": list(self.after), "label": self.label or self.name,
                "branch": self.branch, "outputs": list(self.outputs), "final": sorted(self.final)}


class PlanError(ValueError):
    """The request can't be turned into a plan (a missing input, an impossible combination)."""


class Flow:
    id: ClassVar[str] = "flow"
    name: ClassVar[str] = "Flow"
    description: ClassVar[str] = ""
    requires: ClassVar[set[str]] = set()
    optional: ClassVar[set[str]] = set()
    Request: ClassVar[type[BaseModel]] = BaseModel
    ui: ClassVar[str | None] = "app.html"  # the mini-app page, next to the flow's module
    fail_fast: ClassVar[bool] = True  # a failed step cancels the other branches

    def __init__(self, settings: Any = None) -> None:
        self.settings = settings
        self.log = logging.getLogger(f"chs_server.flows.{self.id}")

    # -- to implement -------------------------------------------------------

    def plan(self, request: BaseModel) -> list[Step]:
        raise NotImplementedError

    def cancels_siblings(self, step: Step, error: dict[str, Any]) -> bool:
        """Whether this step's failure should cancel the steps running on other branches."""
        return self.fail_fast

    # -- helpers ------------------------------------------------------------

    def parse(self, data: dict[str, Any] | BaseModel) -> BaseModel:
        return data if isinstance(data, self.Request) else self.Request.model_validate(data)

    def checked_plan(self, request: BaseModel) -> list[Step]:
        steps = self.plan(request)
        validate_plan(steps)
        return steps

    @classmethod
    def page(cls) -> Path | None:
        if not cls.ui:
            return None
        return Path(inspect.getfile(cls)).resolve().parent / cls.ui

    @classmethod
    def services(cls) -> set[str]:
        return set(cls.requires) | set(cls.optional)


def validate_plan(steps: list[Step]) -> None:
    names = [s.name for s in steps]
    if len(set(names)) != len(names):
        raise PlanError(f"step names repeat: {names}")
    known = set(names)
    for s in steps:
        missing = [a for a in s.after if a not in known]
        if missing:
            raise PlanError(f"step {s.name} waits for unknown steps {missing}")
    order = topological(steps)
    if len(order) != len(steps):
        raise PlanError("the steps wait for each other in a circle")


def topological(steps: list[Step]) -> list[str]:
    after = {s.name: set(s.after) for s in steps}
    done: list[str] = []
    while True:
        ready = [n for n, deps in after.items() if n not in done and deps <= set(done)]
        if not ready:
            return done
        done.extend(ready)


def descendants(steps: list[Step], name: str) -> set[str]:
    out, frontier = set(), {name}
    while frontier:
        nxt = {s.name for s in steps if set(s.after) & frontier} - out
        out |= nxt
        frontier = nxt
    return out


# ---------------------------------------------------------------------------- run state


@dataclass
class StepState:
    name: str
    service: str
    after: list[str] = field(default_factory=list)
    label: str | None = None
    branch: str | None = None
    status: str = "pending"  # pending | queued | running | done | failed | cancelled | skipped
    job_id: str | None = None
    stage: str | None = None
    progress: float | None = None
    started: float | None = None
    finished: float | None = None
    error: dict[str, Any] | None = None
    files: list[str] = field(default_factory=list)
    urls: dict[str, str] = field(default_factory=dict)
    uris: dict[str, str] = field(default_factory=dict)
    attempt: int = 0
    jobs: list[str] = field(default_factory=list)  # every job this step submitted, retries and reruns included
    inputs: dict[str, str] = field(default_factory=dict)  # input name -> core:// URI of the service's copy

    SAVED: ClassVar[tuple[str, ...]] = ("name", "service", "after", "label", "branch", "status", "job_id", "stage",
                                        "progress", "started", "finished", "error", "files", "urls", "uris", "attempt",
                                        "jobs", "inputs")

    def to_json(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.SAVED}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "StepState":
        return cls(**{k: data[k] for k in cls.SAVED if k in data})

    def reset(self) -> None:
        self.status, self.job_id, self.stage, self.progress = "pending", None, None, None
        self.started = self.finished = None
        self.error, self.files, self.urls, self.uris, self.attempt, self.inputs = None, [], {}, {}, 0, {}

    def job(self) -> dict[str, Any]:
        """What later steps see of this step's job."""
        return {"id": self.job_id, "service": self.service, "status": self.status, "files": list(self.files),
                "urls": dict(self.urls), "uris": dict(self.uris)}


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


@dataclass
class FlowRun:
    id: str
    flow: str
    request: dict[str, Any]
    plan: list[dict[str, Any]] = field(default_factory=list)
    steps: dict[str, StepState] = field(default_factory=dict)
    status: str = "queued"
    stage: str | None = None  # what the run as a whole is doing ("starting services", "copying files")
    error: dict[str, Any] | None = None
    outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    executions: int = 0
    services_started: list[str] = field(default_factory=list)
    uploads: dict[str, dict[str, Any]] = field(default_factory=dict)  # name -> {bytes, mime, path, first: [step, input]}
    dir: Path | None = field(default=None, repr=False, compare=False)

    SAVED: ClassVar[tuple[str, ...]] = ("id", "flow", "request", "plan", "status", "stage", "error", "outputs", "created",
                                        "started", "finished", "executions", "services_started", "uploads")

    @property
    def active(self) -> bool:
        return self.status in ACTIVE

    def to_json(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in self.SAVED}
        out["steps"] = [s.to_json() for s in self.steps.values()]
        return out

    @classmethod
    def from_json(cls, data: dict[str, Any], directory: Path | None = None) -> "FlowRun":
        run = cls(**{k: data[k] for k in cls.SAVED if k in data})
        run.steps = {s["name"]: StepState.from_json(s) for s in data.get("steps", [])}
        run.dir = directory
        return run

    def public(self) -> dict[str, Any]:
        out = self.to_json()
        base = f"/v1/flows/{self.flow}/runs/{self.id}"
        out["url"] = base
        out["urls"] = {name: info.get("url") for name, info in self.outputs.items()}
        if self.started:
            out["elapsed_s"] = round((self.finished or time.time()) - self.started, 1)
        return out

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "flow": self.flow, "status": self.status, "stage": self.stage, "created": self.created,
                "finished": self.finished, "error": self.error, "urls": {n: i.get("url") for n, i in self.outputs.items()},
                "steps": {n: s.status for n, s in self.steps.items()}}

    def save(self) -> None:
        if self.dir is None:
            return
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.dir / "run.json.tmp"
            tmp.write_text(json.dumps(self.to_json(), indent=2, default=str), encoding="utf-8")
            os.replace(tmp, self.dir / "run.json")
        except OSError as exc:
            logging.getLogger("chs_server.flows").warning("couldn't save %s: %s", self.dir / "run.json", exc)


# ---------------------------------------------------------------------------- the hub


class FlowHub:
    """In-process fan-out of one flow's events (to its WebSocket clients and tests)."""

    def __init__(self) -> None:
        self._subs: list[tuple[asyncio.Queue, str | None]] = []

    @contextlib.contextmanager
    def subscribe(self, run_id: str | None = None):
        entry = (asyncio.Queue(maxsize=2000), run_id)
        self._subs.append(entry)
        try:
            yield entry[0]
        finally:
            with contextlib.suppress(ValueError):
                self._subs.remove(entry)

    def watch(self, queue: asyncio.Queue, run_id: str | None) -> None:
        """Change what an existing subscription receives (None: every run)."""
        for i, (q, _) in enumerate(self._subs):
            if q is queue:
                self._subs[i] = (q, run_id)

    def publish(self, event: dict[str, Any]) -> None:
        for queue, run_id in list(self._subs):
            if run_id is not None and event.get("run") != run_id:
                continue
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            queue.put_nowait(event)


# ---------------------------------------------------------------------------- the runner


class RunContext:
    """What a step's ``build`` sees: the request and the jobs of the steps that finished."""

    def __init__(self, run: FlowRun, request: BaseModel, client: CoreClient, steps: dict[str, Step]) -> None:
        self.run = run
        self.request = request
        self.client = client
        self.steps = steps

    def has(self, step: str) -> bool:
        st = self.run.steps.get(step)
        return st is not None and st.status == "done"

    def job(self, step: str) -> dict[str, Any]:
        st = self.run.steps.get(step)
        if st is None or st.status != "done":
            raise KeyError(f"step {step} hasn't finished")
        return st.job()

    def job_id(self, step: str) -> str:
        return self.job(step)["id"]

    def uri(self, step: str, file: str) -> str:
        st = self.run.steps[step]
        return st.uris.get(file) or core_uri(st.service, st.job_id or "", file)

    async def fetch(self, step: str, file: str) -> bytes:
        st = self.run.steps[step]
        return await self.client.fetch(st.service, st.job_id or "", file)

    # -- uploads ----------------------------------------------------------------

    def upload_path(self, ref: str) -> Path:
        name = ref[len(UPLOAD_SCHEME):] if ref.startswith(UPLOAD_SCHEME) else ref
        if self.run.dir is None or name not in self.run.uploads:
            raise KeyError(f"this run has no upload {name!r}")
        return self.run.dir / "uploads" / name

    def upload(self, ref: str) -> bytes:
        """The bytes of an uploaded file (``run://<name>``)."""
        return self.upload_path(ref).read_bytes()

    def upload_mime(self, ref: str) -> str:
        name = ref[len(UPLOAD_SCHEME):] if ref.startswith(UPLOAD_SCHEME) else ref
        return (self.run.uploads.get(name) or {}).get("mime") or "application/octet-stream"

    def data_url(self, ref: str) -> str:
        """An upload as a data: URL, for the older services that only take files inline (mesh, rig)."""
        import base64

        return f"data:{self.upload_mime(ref)};base64," + base64.b64encode(self.upload(ref)).decode("ascii")

    def ref(self, value: str) -> str:
        """``value``, or for an upload a ``core://`` URI of a copy a service already holds, when there is one."""
        if not isinstance(value, str) or not value.startswith(UPLOAD_SCHEME):
            return value
        info = self.run.uploads.get(value[len(UPLOAD_SCHEME):]) or {}
        first = info.get("first")
        if first:
            st = self.run.steps.get(first[0])
            if st is not None and st.status == "done" and st.inputs.get(first[1]):
                return st.inputs[first[1]]
        return value


class StepFailed(Exception):
    def __init__(self, error: dict[str, Any]) -> None:
        super().__init__(error.get("message"))
        self.error = error


ServiceWaiter = Callable[[str], Awaitable[bool]]


class FlowRunner:
    """Carries out one execution of a run: the steps that aren't done yet, as their dependencies allow."""

    def __init__(self, flow: Flow, run: FlowRun, request: BaseModel, client: CoreClient, hub: FlowHub, *,
                 step_timeout: float | None = None, wait_for_service: ServiceWaiter | None = None,
                 is_shutting_down: Callable[[], bool] = lambda: False) -> None:
        self.flow = flow
        self.run = run
        self.request = request
        self.client = client
        self.hub = hub
        self.step_timeout = step_timeout
        self.wait_for_service = wait_for_service
        self.is_shutting_down = is_shutting_down
        self.log = flow.log
        self.plan = flow.checked_plan(request)
        self.steps = {s.name: s for s in self.plan}
        self.ctx = RunContext(run, request, client, self.steps)
        self.prepare()

    def prepare(self) -> None:
        """Bring the run's step states in line with the plan (a new run, or one being resumed)."""
        run = self.run
        run.plan = [s.describe() for s in self.plan]
        states = {}
        for s in self.plan:
            st = run.steps.get(s.name) or StepState(name=s.name, service=s.service)
            st.service, st.after, st.label, st.branch = s.service, list(s.after), s.label or s.name, s.branch
            states[s.name] = st
        run.steps = states

    # -- events -------------------------------------------------------------

    def publish_run(self) -> None:
        event = {"event": "run", "flow": self.run.flow, "run": self.run.id, "status": self.run.status,
                 "stage": self.run.stage}
        if self.run.error:
            event["error"] = self.run.error
        if self.run.outputs:
            event["outputs"] = self.run.outputs
            event["urls"] = {n: i.get("url") for n, i in self.run.outputs.items()}
        self.hub.publish(event)

    def publish_step(self, st: StepState, child: dict[str, Any] | None = None) -> None:
        event = {"event": "step", "flow": self.run.flow, "run": self.run.id, "step": st.name, "service": st.service,
                 "job": st.job_id, "status": st.status, "stage": st.stage, "progress": st.progress,
                 "attempt": st.attempt}
        if st.error:
            event["error"] = st.error
        if st.status == "done":
            event.update({"files": st.files, "urls": st.urls, "uris": st.uris})
        if child is not None:
            event["child"] = child
        self.hub.publish(event)

    def set_step(self, st: StepState, status: str, *, error: dict[str, Any] | None = None, save: bool = True) -> None:
        st.status = status
        if status in ("running", "queued") and st.started is None:
            st.started = time.time()
        if status in ("done", "failed", "cancelled", "skipped"):
            st.finished = time.time()
        if error is not None:
            st.error = error
        if save:
            self.run.save()
        self.publish_step(st)

    # -- execution ----------------------------------------------------------

    async def execute(self) -> FlowRun:
        run = self.run
        run.status, run.error, run.finished, run.stage = "running", None, None, None
        run.started = run.started or time.time()
        run.executions += 1
        run.save()
        self.publish_run()
        if any(st.status == "done" for st in run.steps.values()):
            try:
                await self.verify_reused()
            except asyncio.CancelledError:
                self._finish("cancelled", {"code": "cancelled", "message": "the run was cancelled"})
                return run
        pending = [n for n in topological(self.plan) if run.steps[n].status != "done"]
        for name in pending:
            st = run.steps[name]
            if st.status != "pending":
                st.reset()
        tasks: dict[str, asyncio.Task] = {}
        failures: list[tuple[str, dict[str, Any]]] = []
        try:
            while True:
                for name in list(pending):
                    if name in tasks:
                        continue
                    if all(run.steps[d].status == "done" for d in self.steps[name].after):
                        tasks[name] = asyncio.create_task(self._step(self.steps[name]), name=f"flow-{run.id}-{name}")
                if not tasks:
                    break
                finished, _ = await asyncio.wait(tasks.values(), return_when=asyncio.FIRST_COMPLETED)
                for task in finished:
                    name = next(n for n, t in tasks.items() if t is task)
                    del tasks[name]
                    pending.remove(name)
                    st = run.steps[name]
                    if st.status == "done":
                        continue
                    error = st.error or {"code": "step_failed", "message": f"{name} {st.status}"}
                    failures.append((name, error))
                    for d in descendants(self.plan, name):
                        if d in pending and d not in tasks:
                            pending.remove(d)
                            run.steps[d].error = {"code": "skipped", "message": f"{name} didn't finish"}
                            self.set_step(run.steps[d], "skipped")
                    if st.status == "failed" and self.flow.cancels_siblings(self.steps[name], error):
                        for other in list(pending):
                            if other not in tasks:
                                pending.remove(other)
                                run.steps[other].error = {"code": "cancelled",
                                                          "message": f"cancelled because {name} failed"}
                                self.set_step(run.steps[other], "cancelled")
                        for other, t in tasks.items():
                            run.steps[other].error = {"code": "cancelled", "message": f"cancelled because {name} failed"}
                            t.cancel()
        except asyncio.CancelledError:
            for t in tasks.values():
                t.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            for name in pending:
                st = run.steps[name]
                if st.status in ("pending", "queued", "running"):
                    self.set_step(st, "cancelled", save=False)
            if self.is_shutting_down():
                self._finish("failed", {"code": "server_stopped",
                                        "message": "the server stopped during this run; resume it to carry on"})
            else:
                self._finish("cancelled", {"code": "cancelled", "message": "the run was cancelled"})
            return run
        if failures:
            name, error = next(((n, e) for n, e in failures if run.steps[n].status == "failed"), failures[0])
            self._finish("failed", {**error, "step": name})
            return run
        try:
            await self._copy_finals()
        except asyncio.CancelledError:
            self._finish("cancelled", {"code": "cancelled", "message": "the run was cancelled"})
            return run
        except CoreError as exc:
            self._finish("failed", {**exc.to_dict(), "code": "copy_failed", "cause": exc.code})
            return run
        self._finish("done", None)
        return run

    def _finish(self, status: str, error: dict[str, Any] | None) -> None:
        run = self.run
        run.status, run.error, run.finished, run.stage = status, error, time.time(), None
        run.save()
        self.publish_run()
        if status == "done":
            self.log.info("run %s done in %.1f s", run.id, run.finished - (run.started or run.finished))
        else:
            self.log.info("run %s %s: %s", run.id, status, (error or {}).get("message", ""))

    async def _copy_finals(self) -> None:
        run = self.run
        run.stage = "copying files"
        self.publish_run()
        outputs: dict[str, dict[str, Any]] = {}
        for step in self.plan:
            st = run.steps[step.name]
            for out_name, job_file in step.final.items():
                optional = job_file.endswith("?")
                job_file = job_file.rstrip("?")
                if optional and st.files and job_file not in st.files:
                    continue
                try:
                    data = await self.client.fetch(st.service, st.job_id or "", job_file)
                except CoreError:
                    if optional:
                        continue
                    raise
                if run.dir is not None:
                    run.dir.mkdir(parents=True, exist_ok=True)
                    await asyncio.to_thread((run.dir / out_name).write_bytes, data)
                outputs[out_name] = {"url": f"/v1/flows/{run.flow}/runs/{run.id}/{out_name}", "bytes": len(data),
                                     "step": step.name, "uri": st.uris.get(job_file) or core_uri(st.service, st.job_id or "", job_file)}
        run.outputs = outputs

    async def _step(self, step: Step) -> None:
        st = self.run.steps[step.name]
        st.attempt = 0
        timeout = step.timeout or self.step_timeout
        while True:
            st.attempt += 1
            st.error, st.job_id, st.stage, st.progress = None, None, None, None
            self.set_step(st, "queued")
            try:
                await self._attempt(step, st, timeout)
                return
            except _Retry as retry:
                self.log.warning("run %s: %s: %s; trying once more", self.run.id, step.name, retry.reason)
                self.hub.publish({"event": "step", "flow": self.run.flow, "run": self.run.id, "step": st.name,
                                  "service": st.service, "job": st.job_id, "status": "retrying",
                                  "attempt": st.attempt, "error": retry.error})
                continue
            except StepFailed as exc:
                self.set_step(st, "failed", error=exc.error)
                return
            except asyncio.CancelledError:
                if st.job_id and not self.is_shutting_down():
                    with contextlib.suppress(Exception):
                        await asyncio.shield(self.client.cancel(step.service, st.job_id))
                if st.error is None:
                    st.error = {"code": "cancelled", "message": "cancelled"}
                self.set_step(st, "cancelled")
                raise
            except Exception as exc:  # noqa: BLE001 - a bug in a flow's build(), say
                self.log.exception("run %s: step %s failed unexpectedly", self.run.id, step.name)
                self.set_step(st, "failed", error={"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"})
                return

    async def _attempt(self, step: Step, st: StepState, timeout: float | None) -> None:
        first = st.attempt == 1
        try:
            request = step.build(self.ctx)
            if inspect.isawaitable(request):
                request = await request
        except CoreError as exc:
            raise StepFailed({**exc.to_dict(), "stage": "build"}) from None
        except (PlanError, KeyError, ValueError) as exc:
            raise StepFailed({"code": "invalid_request", "message": str(exc), "stage": "build"}) from None
        try:
            job = await self._submit(step, request)
        except CoreError as exc:
            if first and exc.status == 503 and await self._restarting(step.service):
                raise _Retry(f"{step.service} is restarting ({exc.message})", exc.to_dict()) from None
            raise StepFailed(exc.to_dict()) from None
        st.job_id = job.get("id")
        st.jobs.append(st.job_id)
        st.inputs = _input_uris(job)
        st.stage, st.progress = job.get("stage"), job.get("progress")
        self.set_step(st, "running" if job.get("status") == "running" else "queued")

        async def forward(event: dict[str, Any]) -> None:
            name = event.get("event")
            if name in ("started", "stage", "progress") and st.status != "running":
                st.status = "running"
                st.started = st.started or time.time()
                self.run.save()
            if event.get("stage") is not None:
                st.stage = event["stage"]
            if event.get("progress") is not None:
                st.progress = event["progress"]
            if name not in ("done", "failed", "cancelled"):
                self.publish_step(st, child=event)
            else:
                self.hub.publish({"event": "step", "flow": self.run.flow, "run": self.run.id, "step": st.name,
                                  "service": st.service, "job": st.job_id, "status": st.status, "stage": st.stage,
                                  "progress": st.progress, "attempt": st.attempt, "child": event})

        try:
            job = await self.client.wait(step.service, st.job_id, timeout, on_event=forward)
        except JobFailed as exc:
            if first and exc.code in RETRY_CODES and await self._restarting(step.service):
                raise _Retry(f"{step.service} job {st.job_id} ended with {exc.code}", exc.to_dict()) from None
            raise StepFailed(exc.to_dict()) from None
        except asyncio.TimeoutError:
            with contextlib.suppress(Exception):
                await self.client.cancel(step.service, st.job_id)
            raise StepFailed({"code": "timeout", "message": f"{step.service} job {st.job_id} took longer than "
                                                            f"{timeout:.0f} s", "service": step.service}) from None
        except CoreError as exc:  # the job vanished, or the service stayed away
            if first and (exc.status == 503 or exc.code == "unreachable") and await self._restarting(step.service):
                raise _Retry(f"lost {step.service} job {st.job_id} while the service restarted", exc.to_dict()) from None
            raise StepFailed(exc.to_dict()) from None
        st.files = list(job.get("files") or [])
        st.urls = dict(job.get("urls") or {})
        st.uris = dict(job.get("uris") or {})
        st.stage, st.progress = job.get("stage"), 1.0
        self.set_step(st, "done")

    async def _submit(self, step: Step, request: dict[str, Any]) -> dict[str, Any]:
        """Submit a step's job; uploaded files it refers to (``run://``) go along as multipart files."""
        refs = {k: v for k, v in request.items() if isinstance(v, str) and v.startswith(UPLOAD_SCHEME)}
        if not refs:
            return await self.client.submit(step.service, request)
        params = {k: v for k, v in request.items() if k not in refs}
        files = {}
        for field_name, ref in refs.items():
            try:
                data = await asyncio.to_thread(self.ctx.upload, ref)
            except (KeyError, OSError) as exc:
                raise CoreError(f"the run's upload {ref} is gone: {exc}", code="upload_missing") from None
            files[field_name] = (ref[len(UPLOAD_SCHEME):], data, self.ctx.upload_mime(ref))
            info = self.run.uploads.get(ref[len(UPLOAD_SCHEME):])
            if info is not None and not info.get("first"):
                info["first"] = [step.name, field_name]
        return await self.client.submit_form(step.service, params, files)

    async def verify_reused(self) -> list[str]:
        """Before a resume or rerun: steps whose jobs the services no longer have are redone, with what follows."""
        redo: set[str] = set()
        for name in topological(self.plan):
            st = self.run.steps[name]
            if st.status != "done" or name in redo or not st.job_id:
                continue
            try:
                await self.client.get(st.service, st.job_id)
            except CoreError as exc:
                if exc.status == 404 or exc.code in ("job_not_found", "not_found"):
                    self.log.info("run %s: %s job %s is gone; redoing %s", self.run.id, st.service, st.job_id, name)
                    redo |= {name} | descendants(self.plan, name)
        for name in redo:
            self.run.steps[name].reset()
        return sorted(redo)

    async def _restarting(self, service: str) -> bool:
        """Whether the service is coming back (it was restarting); waits for it if so."""
        if self.wait_for_service is not None:
            return await self.wait_for_service(service)
        return False


class _Retry(Exception):
    def __init__(self, reason: str, error: dict[str, Any]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.error = error


def _input_uris(job: dict[str, Any]) -> dict[str, str]:
    """``core://`` URIs of a job's own copies of its inputs, when the service publishes them.

    Read from ``input_uris`` ({input: uri}) or ``uris`` entries under ``in/``, matched to ``inputs``
    ({input: "in/<file>"}).
    """
    explicit = job.get("input_uris")
    if isinstance(explicit, dict):
        return {k: v for k, v in explicit.items() if isinstance(v, str) and v.startswith("core://")}
    inputs, uris = job.get("inputs") or {}, job.get("uris") or {}
    if not isinstance(inputs, dict) or not isinstance(uris, dict):
        return {}
    return {name: uris[path] for name, path in inputs.items() if isinstance(path, str) and path in uris}
