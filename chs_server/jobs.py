"""The uniform job API every motion-pipeline service uses.

A service subclasses :class:`JobEngine`, says what it takes and makes (class attributes), writes
``run(ctx)``, and mounts :func:`job_router`. Every such service then answers the same API::

    GET    /v1/<svc>/schema               request JSON Schema, file inputs, outputs, stages, live
    POST   /v1/<svc>/jobs                 JSON params -> 202 + the job
    POST   /v1/<svc>/jobs/form            multipart: "params" (JSON text) + one file per file input
    GET    /v1/<svc>/jobs                 recent jobs, newest first
    GET    /v1/<svc>/jobs/{id}            status | stage | progress | urls | uris | error
    GET    /v1/<svc>/jobs/{id}/{file}     one of the job's files
    GET    /v1/<svc>/jobs/{id}/in/{file}  the job's copy of one of its inputs
    POST   /v1/<svc>/jobs/{id}/cancel
    DELETE /v1/<svc>/jobs/{id}
    POST   /v1/<svc>/generate             submit, wait, answer with the main file (?timeout=)
    GET    /v1/<svc>/status               engine state, queue, running jobs, timings
    WS     /v1/<svc>/ws                   submit / watch jobs and get their events; live sessions

Files cross services as URIs: a job's file is ``core://<svc>/jobs/<id>/<file>`` (or, on another
CORE listed in ``CHS_CORE_PEERS``, ``core://<host>:<port>/<svc>/jobs/<id>/<file>``). A file input can
be sent as an upload, or as a string param holding such a URI, an ``http(s)://`` URL (not to this
machine or the LAN unless ``CHS_ALLOW_PRIVATE_URLS``) or a ``data:`` URL; every input is fetched into
``<job dir>/in/`` when the job is submitted, so a bad input fails at once. Those copies are served too
(``GET /v1/<svc>/jobs/<id>/in/<file>``, ``core://<svc>/jobs/<id>/in/<file>``, listed in a job's
``input_uris``), so a later job can point at an earlier job's input instead of sending it again.

Jobs live in ``<root>/<job id>/`` with their ``job.json``, inputs (``in/``) and outputs; the
history survives restarts and the oldest finished jobs are pruned past ``keep_jobs``.

Events (REST clients poll; WebSocket clients and in-process code subscribe to ``engine.hub``)::

    {"event": "queued" | "started" | "stage" | "progress" | "done" | "failed" | "cancelled",
     "service": "<svc>", "job": "<id>", "stage"?, "progress"?, "files"?, "urls"?, "uris"?, "error"?}
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import ipaddress
import json
import logging
import mimetypes
import os
import re
import shutil
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from functools import lru_cache
from typing import Any, AsyncIterator, Awaitable, Callable
from urllib.parse import unquote, unquote_to_bytes, urljoin, urlsplit

import httpx
from fastapi import APIRouter, Depends, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from .auth import require_api_key, websocket_authorized
from .config import ROOT
from .errors import ChsError, InputError, NotReadyError, QueueFullError, TooLargeError
from .gpu import Timings
from .services import ServiceStopped

log = logging.getLogger("chs_server.jobs")

JOB_STATES = ("queued", "running", "done", "failed", "cancelled")
FINISHED = frozenset({"done", "failed", "cancelled"})
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class JobNotFound(ChsError):
    status_code = 404
    code = "job_not_found"


class JobConflict(ChsError):
    status_code = 409
    code = "job_conflict"


class WorkerRecycled(ChsError):
    """The service's worker process was restarted (e.g. after a CUDA error) and took this job with it.
    Callers may submit the job once more."""

    status_code = 503
    code = "worker_recycled"


class JobCancelled(ChsError):
    """Raised inside a job (by ``ctx.check_cancelled()``) when it has been asked to stop."""

    status_code = 409
    code = "cancelled"

    def __init__(self, message: str = "the job was cancelled") -> None:
        super().__init__(message)


class JobSettings(BaseSettings):
    """Settings for fetching job inputs (``CHS_CORE_PEERS``, ``CHS_ALLOW_PRIVATE_URLS``)."""

    model_config = SettingsConfigDict(env_prefix="CHS_", env_file=ROOT / ".env", env_file_encoding="utf-8",
                                      extra="ignore")

    # Other COREs that core://<host>:<port>/... inputs may come from (comma-separated host[:port], port 8080 if
    # left out). Only these hosts are ever sent this CORE's API key.
    core_peers: str = ""
    # http(s) inputs to loopback, link-local, private or unspecified addresses are refused unless this is true.
    allow_private_urls: bool = False

    def peers(self) -> set[str]:
        return {_host_port(p.strip()) for p in self.core_peers.split(",") if p.strip()}


@lru_cache(maxsize=1)
def job_settings() -> JobSettings:
    return JobSettings()


def _host_port(netloc: str) -> str:
    """``host[:port]`` -> ``host:port`` (lower case, port 8080 when missing)."""
    netloc = netloc.strip().lower()
    if netloc.startswith("["):  # [v6]:port
        host, _, rest = netloc[1:].partition("]")
        return f"[{host}]:{rest.lstrip(':') or 8080}"
    host, sep, port = netloc.rpartition(":")
    return netloc + ":8080" if not sep or not port.isdigit() else f"{host}:{port}"


def _safe_name(name: str, what: str = "file name") -> str:
    if not isinstance(name, str) or not _SAFE_NAME.match(name) or ".." in name:
        raise InputError(f"bad {what} {name!r}: use letters, digits, '.', '_' and '-'")
    return name


# ---------------------------------------------------------------------------- jobs


@dataclass
class Job:
    id: str
    created: float
    params: dict[str, Any]
    inputs: dict[str, str] = field(default_factory=dict)  # input name -> file inside the job dir (in/<name>.<ext>)
    status: str = "queued"  # queued | running | done | failed | cancelled
    stage: str | None = None
    progress: float = 0.0
    error: dict[str, str] | None = None  # {"code", "message"}
    started: float | None = None
    finished: float | None = None
    timings: dict[str, float] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)  # output files inside the job dir
    cancel_requested: bool = False
    done: asyncio.Event | None = field(default=None, repr=False, compare=False)

    SAVED = ("id", "created", "params", "inputs", "status", "stage", "progress", "error", "started", "finished",
             "timings", "stats", "files", "cancel_requested")

    @property
    def finished_state(self) -> bool:
        return self.status in FINISHED

    def to_json(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.SAVED}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Job":
        return cls(**{k: data[k] for k in cls.SAVED if k in data})

    def urls(self, service_id: str) -> dict[str, str]:
        return {name: f"/v1/{service_id}/jobs/{self.id}/{name}" for name in self.files}

    def uris(self, service_id: str) -> dict[str, str]:
        return {name: f"core://{service_id}/jobs/{self.id}/{name}" for name in self.files}

    def input_uris(self, service_id: str) -> dict[str, str]:
        """The job's own copies of its file inputs, for later jobs to point at (``core://<svc>/jobs/<id>/in/<file>``)."""
        return {name: f"core://{service_id}/jobs/{self.id}/{path}" for name, path in self.inputs.items()}

    def public(self, service_id: str, queue_position: int | None = None) -> dict[str, Any]:
        out = self.to_json()
        out["service"] = service_id
        out["urls"] = self.urls(service_id)
        out["uris"] = self.uris(service_id)
        out["input_urls"] = {name: f"/v1/{service_id}/jobs/{self.id}/{path}" for name, path in self.inputs.items()}
        out["input_uris"] = self.input_uris(service_id)
        out["queue_position"] = queue_position
        out["elapsed_s"] = round((self.finished or time.time()) - self.started, 1) if self.started else None
        return out


# ---------------------------------------------------------------------------- events


class Subscription:
    """Events from an :class:`EventHub`, as an async iterator (or ``await sub.get()``).

    A subscription to one job ends (``async for`` stops) after that job's done / failed /
    cancelled event. If the reader falls behind, the oldest events are dropped (``dropped`` counts them).
    """

    def __init__(self, hub: "EventHub", job_id: str | None, maxsize: int) -> None:
        self.hub = hub
        self.job_id = job_id
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize)
        self.dropped = 0
        self._ended = False

    def push(self, event: dict[str, Any]) -> None:
        if self.job_id is not None and event.get("job") != self.job_id:
            return
        while self.queue.full():
            self.queue.get_nowait()
            self.dropped += 1
        self.queue.put_nowait(event)
        if self.job_id is not None and event.get("event") in FINISHED:
            self.hub.unsubscribe(self)  # nothing more will come for this job

    async def get(self) -> dict[str, Any]:
        return await self.queue.get()

    def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        return self

    async def __anext__(self) -> dict[str, Any]:
        if self._ended:
            raise StopAsyncIteration
        event = await self.queue.get()
        if self.job_id is not None and event.get("event") in FINISHED:
            self._ended = True
        return event

    def close(self) -> None:
        self.hub.unsubscribe(self)

    def __enter__(self) -> "Subscription":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class EventHub:
    """Fans a service's job events out to every subscriber. Call it on the event loop's thread."""

    def __init__(self, maxsize: int = 512) -> None:
        self.maxsize = maxsize
        self.subscribers: set[Subscription] = set()

    def publish(self, event: dict[str, Any]) -> None:
        for sub in list(self.subscribers):
            sub.push(event)

    def subscribe(self, job_id: str | None = None) -> Subscription:
        """Every event (``job_id=None``) or one job's. Close it (or use ``with``) when done."""
        sub = Subscription(self, job_id, self.maxsize)
        self.subscribers.add(sub)
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        self.subscribers.discard(sub)


# ---------------------------------------------------------------------------- inside a job


class JobContext:
    """What ``JobEngine.run`` gets: the job, its folder, and ways to report and to stop."""

    def __init__(self, engine: "JobEngine", job: Job) -> None:
        self.engine = engine
        self.job = job
        self.dir = engine.job_dir(job)
        self.log = logging.getLogger(f"chs_server.{engine.service_id}")
        self._last_progress = (0.0, 0.0)  # (value, monotonic time) last published

    @property
    def params(self) -> dict[str, Any]:
        return self.job.params

    def stage(self, name: str, progress: float | None = None) -> None:
        """Enter a stage (one of the engine's ``stages``), optionally moving the progress bar too."""
        self.job.stage = name
        if progress is not None:
            self.job.progress = round(min(1.0, max(0.0, float(progress))), 4)
        self.engine._save(self.job)
        self.engine._publish("stage", self.job, stage=name, progress=self.job.progress)

    def progress(self, value: float) -> None:
        """Overall progress, 0..1. Events are sent at most every 0.1 s or 1 %."""
        value = round(min(1.0, max(0.0, float(value))), 4)
        self.job.progress = value
        last, at = self._last_progress
        now = time.monotonic()
        if abs(value - last) >= 0.01 or now - at >= 0.1 or value >= 1.0:
            self._last_progress = (value, now)
            self.engine._publish("progress", self.job, stage=self.job.stage, progress=value)

    def check_cancelled(self) -> None:
        """Raise :class:`JobCancelled` if someone asked for this job to stop."""
        if self.job.cancel_requested:
            raise JobCancelled()

    def add_file(self, name: str) -> Path:
        """Register an output file and return where to write it. Files that don't exist when
        the job ends are dropped from the list."""
        _safe_name(name)
        if name not in self.job.files:
            self.job.files.append(name)
        return self.dir / name

    def has_input(self, name: str) -> bool:
        return name in self.job.inputs

    def input(self, name: str) -> Path:
        """The local copy of file input ``name``."""
        try:
            return self.dir / self.job.inputs[name]
        except KeyError:
            raise InputError(f"this job has no {name!r} input") from None


# ---------------------------------------------------------------------------- live sessions


class LiveSession:
    """A live WebSocket session (pose streaming, steering). ``job_router(live=factory)`` makes one per
    ``{"op": "open"}`` with ``factory(engine)``; override what you need.

    * ``open(msg)``: the ``open`` message; returns the payload of the ``opened`` event.
    * ``message(msg)``: any other JSON op while open; a returned dict is sent back (with ``ref``).
    * ``binary(data)``: a binary frame; returned bytes are sent back.
    * ``run(send)``: an optional push loop (e.g. 30 Hz) started after ``open``; ``await send(x)`` sends
      bytes as a binary frame or a dict as JSON. It is cancelled on close.
    * ``close()``: on ``{"op": "close"}``, a new ``open`` or disconnect.
    """

    async def open(self, msg: dict[str, Any]) -> dict[str, Any]:
        return {}

    async def message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        raise InputError(f"unknown op {msg.get('op')!r}")

    async def binary(self, data: bytes) -> bytes | None:
        return None

    async def run(self, send_binary: Callable[[Any], Awaitable[None]]) -> None:
        return None

    async def close(self) -> None:
        return None


# ---------------------------------------------------------------------------- the engine


class JobEngine:
    """A queue of jobs for one service. Subclass it and set the class attributes, then write ``run``.

    ``state`` is ``starting`` | ``loading`` | ``ready`` | ``error`` | ``stopped``. Jobs can be submitted
    while starting or loading and wait in the queue; they run only while ``ready``. A subclass that
    loads a model or starts a worker sets ``self.state = "loading"`` after ``await super().start()``,
    then ``"ready"`` (or ``"error"`` with ``self.error``, which fails what is queued).
    """

    service_id: str = "jobs"
    files: dict[str, str] = {}  # output file name -> media type
    main_file: str = ""  # what POST /generate answers with
    file_inputs: dict[str, str] = {}  # input name -> description
    optional_inputs: frozenset[str] = frozenset()  # file inputs that may be left out (the rest are required)
    outputs: dict[str, str] = {}  # output file -> contract name (core-motion, core-bonemap, glb...), for /schema
    request_model: type[BaseModel] | None = None
    stages: tuple[str, ...] = ()
    max_input_bytes: int = 512 * 1024 * 1024
    cancel_grace_s: float = 10.0  # after a cancel, how long run() gets to notice before its task is cancelled

    def __init__(self, settings: Any, app: Any, *, root: Path, keep_jobs: int = 100, max_queue: int = 8,
                 job_timeout_s: float = 3600.0, concurrency: int = 1) -> None:
        self.settings = settings
        self.app = app
        self.root = Path(root)
        self.keep_jobs = max(1, int(keep_jobs))
        self.max_queue = int(max_queue)
        self.job_timeout_s = float(job_timeout_s)
        self.concurrency = max(1, int(concurrency))
        self.state = "stopped"
        self.error: str | None = None
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.queue: deque[str] = deque()
        self.running: dict[str, Job] = {}
        self.hub = EventHub()
        self.timings = Timings(maxlen=128)
        self.jobs_total = 0
        self.log = logging.getLogger(f"chs_server.{self.service_id}")
        self._wake: asyncio.Event | None = None
        self._runners: list[asyncio.Task] = []
        self._job_tasks: dict[str, asyncio.Task] = {}
        self._background: set[asyncio.Task] = set()
        self._closing = False

    # -- to override --------------------------------------------------------------

    async def run(self, ctx: JobContext) -> None:
        """Do the job: read ``ctx.params`` / ``ctx.input(name)``, write ``ctx.add_file(name)``, report
        with ``ctx.stage`` / ``ctx.progress``, call ``ctx.check_cancelled()`` between steps, and put
        anything worth showing in ``ctx.job.stats`` / ``ctx.job.timings`` (``*_ms``). Raise a
        ``ChsError`` for a failure with a clear code."""
        raise NotImplementedError

    def validate(self, params: dict[str, Any]) -> dict[str, Any]:
        """Check and normalise a request; raise ``InputError``. Default: ``request_model``."""
        if not isinstance(params, dict):
            raise InputError("the request must be a JSON object")
        if self.request_model is None:
            return dict(params)
        try:
            return self.request_model.model_validate(params).model_dump(mode="json")
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'request'}: {e['msg']}" for e in exc.errors())
            raise InputError(problems or str(exc)) from None

    async def accept(self, job: Job) -> None:
        """Optional: look at a new job's inputs (already in ``in/``) and raise ``InputError`` to refuse it."""

    async def on_cancel(self, job: Job) -> None:
        """Optional: a running job was asked to stop (e.g. tell a worker process)."""

    # -- lifecycle ----------------------------------------------------------------

    async def start(self) -> None:
        self._closing = False
        self._wake = asyncio.Event()
        self.root.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(self._load_history)
        self.state, self.error = "ready", None
        self._runners = [asyncio.create_task(self._runner(), name=f"{self.service_id}-runner-{i}")
                         for i in range(self.concurrency)]

    async def stop(self) -> None:
        self._closing = True
        self.state = "stopping"
        for task in [*self._runners, *self._background]:
            task.cancel()
        for task in [*self._runners, *self._background]:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._runners, self._background = [], set()
        stopped = {"code": "service_stopped", "message": f"the {self.service_id} service was switched off"}
        for job in list(self.jobs.values()):
            if not job.finished_state:
                self._finish(job, "failed", error=stopped)
        self.queue.clear()
        self.running.clear()
        self.state = "stopped"

    # -- history ------------------------------------------------------------------

    def _load_history(self) -> None:
        jobs = []
        for path in self.root.glob("*/job.json"):
            try:
                job = Job.from_json(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError) as exc:
                self.log.warning("skipping unreadable %s: %s", path, exc)
                continue
            if job.id != path.parent.name:
                continue
            if not job.finished_state:
                job.status = "failed"
                job.error = {"code": "server_restarted", "message": "the server stopped before this job finished"}
                job.finished = job.finished or time.time()
                self._save(job)
            jobs.append(job)
        jobs.sort(key=lambda j: j.created)
        self.jobs = OrderedDict((j.id, j) for j in jobs)
        self._prune()

    def job_dir(self, job: Job | str) -> Path:
        job_id = job if isinstance(job, str) else job.id
        if not isinstance(job_id, str) or not _SAFE_NAME.match(job_id):
            raise JobNotFound(f"no {self.service_id} job {job_id!r}")
        return self.root / job_id

    def _save(self, job: Job) -> None:
        d = self.job_dir(job)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(job.to_json(), indent=1), encoding="utf-8")
        os.replace(tmp, d / "job.json")

    def _prune(self) -> None:
        finished = [j for j in self.jobs.values() if j.finished_state]
        for job in finished[: max(0, len(self.jobs) - self.keep_jobs)]:
            self.jobs.pop(job.id, None)
            shutil.rmtree(self.job_dir(job), ignore_errors=True)

    # -- the API ------------------------------------------------------------------

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise JobNotFound(f"no {self.service_id} job {job_id!r}")
        return job

    def position(self, job: Job) -> int | None:
        try:
            return list(self.queue).index(job.id) + 1
        except ValueError:
            return None

    def public(self, job: Job) -> dict[str, Any]:
        out = job.public(self.service_id, self.position(job))
        if job.status == "queued" and self.state != "ready":
            out["waiting_for"] = f"the {self.service_id} engine is {self.state}"
        return out

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        return [self.public(j) for j in reversed(list(self.jobs.values())[-limit:])]

    async def submit(self, params: dict[str, Any] | None = None,
                     uploads: dict[str, bytes | tuple[str, bytes]] | None = None) -> Job:
        """Validate, fetch every file input into ``<job dir>/in/``, and queue. ``uploads`` maps file
        input names to bytes or ``(filename, bytes)``; a file input can instead be a string param
        holding a ``core://``, ``http(s)://`` or ``data:`` URL.

        Uploaded and ``data:`` inputs are not kept in ``params``: the param becomes the job's own copy,
        ``core://<svc>/jobs/<id>/in/<file>`` (read files with ``ctx.input(name)``, never from params)."""
        self._check_open()
        params = self.validate(params if params is not None else {})
        uploads = dict(uploads or {})
        unknown = [n for n in uploads if n not in self.file_inputs]
        if unknown:
            raise InputError(f"unknown file input {', '.join(unknown)}; this service takes "
                             f"{', '.join(self.file_inputs) or 'no files'}")
        self._check_room()
        job = Job(id=uuid.uuid4().hex[:12], created=time.time(), params=params)
        job.done = asyncio.Event()
        d = self.job_dir(job)
        (d / "in").mkdir(parents=True, exist_ok=True)
        try:
            for name in self.file_inputs:
                dest = d / "in" / name
                if name in uploads:
                    value = uploads[name]
                    filename, data = value if isinstance(value, tuple) else ("", value)
                    if len(data) > self.max_input_bytes:
                        raise TooLargeError(f"{name} is {len(data)} bytes; the limit is {self.max_input_bytes}")
                    suffix = Path(filename or "").suffix
                    path = dest.with_name(name + suffix) if _SAFE_NAME.match(name + suffix) else dest
                    await asyncio.to_thread(path.write_bytes, data)
                elif isinstance(params.get(name), str) and params[name]:
                    value = params[name]
                    path = await resolve_input(self.app, value, dest, max_bytes=self.max_input_bytes)
                elif name in self.optional_inputs:
                    continue
                else:
                    raise InputError(f"{name} is missing: upload it, or send a core://, http(s):// or data: URL "
                                     f"({self.file_inputs[name]})")
                job.inputs[name] = path.relative_to(d).as_posix()
                if name in uploads or str(params.get(name) or "").startswith("data:"):
                    params[name] = f"core://{self.service_id}/jobs/{job.id}/{job.inputs[name]}"
            await self.accept(job)
            # Fetching inputs takes a while: the engine may have stopped, or the queue filled, meanwhile.
            self._check_open()
            self._check_room()
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        self._save(job)
        self.jobs[job.id] = job
        self.queue.append(job.id)
        self._prune()
        self.log.info("%s job %s queued", self.service_id, job.id)
        self._publish("queued", job)
        if self._wake is not None:
            self._wake.set()
        return job

    def _check_open(self) -> None:
        if self._closing or self.state in ("stopped", "stopping"):
            raise ServiceStopped(f"the {self.service_id} service is switched off")
        if self.state == "error":
            raise NotReadyError(f"the {self.service_id} service failed" + (f": {self.error}" if self.error else ""))

    def _check_room(self) -> None:
        if len(self.queue) >= self.max_queue:
            raise QueueFullError(f"{len(self.queue)} {self.service_id} jobs are already waiting; the limit is {self.max_queue}")

    async def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.finished_state:
            return job
        job.cancel_requested = True
        if job.id in self.queue:
            self.queue.remove(job.id)
            self._finish(job, "cancelled", error={"code": "cancelled", "message": "cancelled before it started"})
            return job
        self._save(job)
        try:
            await self.on_cancel(job)
        except Exception:  # noqa: BLE001
            self.log.exception("on_cancel failed for %s", job.id)
        task = self._job_tasks.get(job.id)
        if task is not None:
            self._spawn(self._hard_cancel(job, task))
        return job

    async def _hard_cancel(self, job: Job, task: asyncio.Task) -> None:
        try:
            await asyncio.wait_for(asyncio.shield(task), self.cancel_grace_s)
        except asyncio.TimeoutError:
            self.log.info("%s job %s didn't stop by itself; cancelling it", self.service_id, job.id)
            task.cancel()
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass

    def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        if not job.finished_state:
            raise JobConflict("cancel the job before deleting it")
        self.jobs.pop(job.id, None)
        shutil.rmtree(self.job_dir(job), ignore_errors=True)

    async def wait(self, job: Job, timeout: float | None = None) -> Job:
        """Wait until the job has finished; ``asyncio.TimeoutError`` after ``timeout`` seconds."""
        if not job.finished_state and job.done is not None:
            await asyncio.wait_for(job.done.wait(), timeout)
        return job

    def info(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for j in self.jobs.values():
            counts[j.status] = counts.get(j.status, 0) + 1
        return {
            "service": self.service_id, "state": self.state, "error": self.error,
            "queue": len(self.queue), "running": [self.public(j) for j in self.running.values()],
            "jobs": counts, "jobs_done_this_run": self.jobs_total, "timings": self.timings.snapshot(),
            "limits": {"max_queue": self.max_queue, "concurrency": self.concurrency, "keep_jobs": self.keep_jobs,
                       "job_timeout_s": self.job_timeout_s, "max_input_bytes": self.max_input_bytes},
        }

    def schema(self) -> dict[str, Any]:
        return {"service": self.service_id,
                "request": self.request_model.model_json_schema() if self.request_model else {"type": "object"},
                "file_inputs": dict(self.file_inputs), "optional_inputs": sorted(self.optional_inputs),
                "outputs": dict(self.outputs), "files": dict(self.files), "main_file": self.main_file,
                "stages": list(self.stages)}

    # -- running ------------------------------------------------------------------

    def _spawn(self, coro: Awaitable[Any]) -> None:
        task = asyncio.ensure_future(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _publish(self, event: str, job: Job, **data: Any) -> None:
        self.hub.publish({"event": event, "service": self.service_id, "job": job.id, **data})

    def _finish(self, job: Job, status: str, error: dict[str, str] | None = None) -> None:
        job.status, job.error, job.finished = status, error, time.time()
        if status == "done":
            job.progress, job.stage = 1.0, "done"
            d = self.job_dir(job)
            missing = [n for n in job.files if not (d / n).exists()]
            if missing:
                self.log.warning("%s job %s registered files it didn't write: %s", self.service_id, job.id, ", ".join(missing))
                job.files = [n for n in job.files if n not in missing]
        self._save(job)
        if status == "done":
            self._publish("done", job, files=list(job.files), urls=job.urls(self.service_id),
                          uris=job.uris(self.service_id))
        else:
            self._publish(status, job, error=error)
        if job.done is not None:
            job.done.set()

    async def _runner(self) -> None:
        assert self._wake is not None
        while True:
            if not self.queue or self.state != "ready":
                if self.queue and self.state == "error":
                    for job_id in list(self.queue):
                        self.queue.remove(job_id)
                        self._finish(self.jobs[job_id], "failed", error={
                            "code": "engine_error", "message": self.error or f"the {self.service_id} engine failed"})
                    continue
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), 0.5 if self.queue else 5.0)
                except asyncio.TimeoutError:
                    if (task := asyncio.current_task()) is not None and task.cancelling():
                        raise asyncio.CancelledError from None  # a stop() landed in the same tick as the timeout
                continue
            job = self.jobs.get(self.queue.popleft())
            if job is None or job.finished_state:
                continue
            await self._execute(job)
            self._prune()

    async def _execute(self, job: Job) -> None:
        job.status, job.started, job.progress = "running", time.time(), 0.0
        job.timings["wait_ms"] = round((job.started - job.created) * 1000, 1)
        self.running[job.id] = job
        self._save(job)
        self._publish("started", job)
        ctx = JobContext(self, job)
        t0 = time.perf_counter()
        task = asyncio.create_task(self.run(ctx), name=f"{self.service_id}-job-{job.id}")
        self._job_tasks[job.id] = task
        try:
            await asyncio.wait_for(task, self.job_timeout_s if self.job_timeout_s > 0 else None)
        except asyncio.CancelledError:
            if self._closing or not job.cancel_requested:
                self._finish(job, "failed", error={"code": "service_stopped",
                                                   "message": f"the {self.service_id} service was switched off"})
                raise
            self._finish(job, "cancelled", error=JobCancelled().to_dict())
        except asyncio.TimeoutError:
            if not task.cancelled():  # run() itself raised TimeoutError
                self.log.exception("%s job %s failed", self.service_id, job.id)
                self._finish(job, "failed", error={"code": "internal_error", "message": "TimeoutError"})
            else:
                await self._notify_cancel(job)
                self._finish(job, "failed", error={"code": "timeout",
                                                   "message": f"the job took longer than {self.job_timeout_s:.0f} s"})
        except JobCancelled as exc:
            self._finish(job, "cancelled", error=exc.to_dict())
        except ChsError as exc:
            self._finish(job, "failed", error=exc.to_dict())
        except Exception as exc:  # noqa: BLE001
            self.log.exception("%s job %s failed", self.service_id, job.id)
            self._finish(job, "failed", error={"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"})
        else:
            job.timings["job_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            self.jobs_total += 1
            self.timings.add(**{k: v for k, v in job.timings.items()
                                if k.endswith("_ms") and isinstance(v, (int, float)) and not isinstance(v, bool)})
            self._finish(job, "done")
            self.log.info("%s job %s done in %.1f s", self.service_id, job.id, job.timings["job_ms"] / 1000)
        finally:
            self.running.pop(job.id, None)
            self._job_tasks.pop(job.id, None)
        if job.status != "done":
            self.log.info("%s job %s %s: %s", self.service_id, job.id, job.status, (job.error or {}).get("message", ""))

    async def _notify_cancel(self, job: Job) -> None:
        try:
            await self.on_cancel(job)
        except Exception:  # noqa: BLE001
            self.log.exception("on_cancel failed for %s", job.id)


# ---------------------------------------------------------------------------- fetching inputs

MAX_REDIRECTS = 5


def _suffix_for(dest: Path, name: str) -> Path:
    """``dest`` with the source's extension when ``dest`` has none."""
    suffix = Path(name).suffix if name else ""
    if dest.suffix or not suffix or not _SAFE_NAME.match(dest.name + suffix):
        return dest
    return dest.with_name(dest.name + suffix)


def _blocked_address(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Addresses an http(s) input may not point at without ``CHS_ALLOW_PRIVATE_URLS``: this machine
    (where loopback counts as admin), the LAN, link-local, unspecified, multicast and reserved ranges."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_unspecified or ip.is_multicast
            or ip.is_reserved)


async def _check_host(host: str, port: int) -> None:
    """Refuse an http(s) input whose host resolves to a blocked address (see :func:`_blocked_address`)."""
    if job_settings().allow_private_urls:
        return
    try:
        addresses = [ipaddress.ip_address(host.strip("[]"))]
    except ValueError:
        try:
            infos = await asyncio.get_running_loop().getaddrinfo(host, port)
        except OSError as exc:
            raise InputError(f"could not resolve {host}: {exc}") from None
        addresses = [ipaddress.ip_address(info[4][0].split("%")[0]) for info in infos]
    if not addresses or any(_blocked_address(a) for a in addresses):
        raise InputError(f"inputs from {host} aren't allowed: it is on this machine or the local network "
                         "(set CHS_ALLOW_PRIVATE_URLS=true to allow, or CHS_CORE_PEERS for another CORE)")


async def _download(url: str, dest: Path, max_bytes: int, *, peer: bool = False,
                    headers: dict[str, str] | None = None, what: str = "") -> Path:
    """GET ``url`` into ``dest``. Redirects are followed by hand (at most 5), each hop checked like the
    first; ``peer`` (an allowed CORE) skips the address check and is not redirected."""
    what = what or url
    try:
        async with httpx.AsyncClient(follow_redirects=False, timeout=httpx.Timeout(120.0, connect=10.0),
                                     trust_env=False) as client:
            for _hop in range(MAX_REDIRECTS + 1):
                parts = urlsplit(url)
                if parts.scheme not in ("http", "https") or not parts.hostname:
                    raise InputError(f"{what}: only http(s) URLs can be fetched, not {url[:80]}")
                if not peer:
                    await _check_host(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
                async with client.stream("GET", url, headers=headers) as r:
                    if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                        if peer:
                            raise InputError(f"{what} answered a redirect; CORE peers are fetched directly")
                        url = urljoin(url, r.headers["location"])
                        continue
                    if r.status_code != 200:
                        body = (await r.aread())[:2000]
                        message = f"{what} answered {r.status_code}"
                        try:
                            message += ": " + json.loads(body)["error"]["message"]
                        except (ValueError, KeyError, TypeError):
                            pass
                        error_cls = {404: JobNotFound, 409: JobConflict, 413: TooLargeError}.get(r.status_code, InputError)
                        raise error_cls(message)
                    declared = int(r.headers.get("content-length") or 0)
                    if declared > max_bytes:
                        raise TooLargeError(f"{what} is {declared} bytes; the limit is {max_bytes}")
                    tmp = dest.with_name(dest.name + ".part")
                    size = 0
                    with open(tmp, "wb") as f:
                        async for chunk in r.aiter_bytes():
                            size += len(chunk)
                            if size > max_bytes:
                                f.close()
                                tmp.unlink(missing_ok=True)
                                raise TooLargeError(f"{what} is over the {max_bytes}-byte limit")
                            f.write(chunk)
                    os.replace(tmp, dest)
                    return dest
            raise InputError(f"{what}: more than {MAX_REDIRECTS} redirects")
    except httpx.HTTPError as exc:
        raise InputError(f"could not fetch {what}: {type(exc).__name__}: {exc}") from None


def _parse_job_path(segments: list[str]) -> tuple[str, str, bool] | None:
    """``jobs/<id>/<file>`` -> (id, file, False); ``jobs/<id>/in/<file>`` -> (id, file, True)."""
    if len(segments) == 3 and segments[0] == "jobs":
        return segments[1], segments[2], False
    if len(segments) == 4 and segments[0] == "jobs" and segments[2] == "in":
        return segments[1], segments[3], True
    return None


async def resolve_input(app: Any, value: str, dest: Path, *, max_bytes: int) -> Path:
    """Fetch a file input into ``dest`` and return the path written (``dest``, plus the source's
    extension when ``dest`` has none).

    * ``core://<service>/jobs/<id>/<file>``: a done job's output in this CORE;
      ``core://<service>/jobs/<id>/in/<file>``: a job's own copy of one of its inputs (any status);
    * ``core://<host>:<port>/<service>/jobs/<id>/[in/]<file>``: the same on another CORE, which must be
      listed in ``CHS_CORE_PEERS`` (port 8080 if left out); only peers get this CORE's API key;
    * ``http(s)://...``: downloaded, but not from this machine or the LAN unless ``CHS_ALLOW_PRIVATE_URLS``;
    * ``data:[<type>][;base64],<data>``: decoded.
    """
    if not isinstance(value, str) or not value:
        raise InputError("a file input must be a URI string")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if value.startswith("core://"):
        parts = urlsplit(value)
        segments = [unquote(s) for s in parts.path.split("/") if s]
        local = _parse_job_path(segments)
        if local is not None:
            job_id, name, is_input = local
            return await _copy_local(app, parts.netloc, job_id, name, is_input, dest, max_bytes, value)
        remote = _parse_job_path(segments[1:]) if segments else None
        if remote is not None:
            host = _host_port(parts.netloc)
            if host not in job_settings().peers():
                raise InputError(f"{value}: {parts.netloc} isn't one of this CORE's peers (add it to CHS_CORE_PEERS)")
            service = segments[0]
            job_id, name, is_input = remote
            for s in (service, job_id, name):
                _safe_name(s, "core:// URI part")
            settings = getattr(getattr(app, "state", None), "settings", None)
            key = getattr(settings, "api_key", None)
            path = f"/v1/{service}/jobs/{job_id}/{'in/' if is_input else ''}{name}"
            return await _download(f"http://{host}{path}", _suffix_for(dest, name), max_bytes, peer=True,
                                   headers={"X-API-Key": key} if key else None, what=value)
        raise InputError(f"{value!r} isn't a job file URI (core://<service>/jobs/<id>/<file>)")
    if value.startswith(("http://", "https://")):
        return await _download(value, _suffix_for(dest, Path(urlsplit(value).path).name), max_bytes)
    if value.startswith("data:"):
        header, sep, payload = value.partition(",")
        if not sep:
            raise InputError("a data: URL needs a comma before its data")
        try:
            if header.endswith(";base64"):
                data = base64.b64decode(re.sub(r"\s+", "", payload), validate=True)
            else:
                data = unquote_to_bytes(payload)
        except (binascii.Error, ValueError):
            raise InputError("the data: URL isn't valid base64") from None
        if len(data) > max_bytes:
            raise TooLargeError(f"the data: URL holds {len(data)} bytes; the limit is {max_bytes}")
        media = header[5:].split(";")[0]
        ext = {"model/gltf-binary": ".glb", "application/json": ".json"}.get(media) or (
            mimetypes.guess_extension(media) if media else None) or ""
        path = _suffix_for(dest, "x" + ext)
        await asyncio.to_thread(path.write_bytes, data)
        return path
    raise InputError("a file input must be an upload or a core://, http(s):// or data: URL")


def job_input_path(engine: Any, job: Any, name: str) -> Path:
    """The path of one of a job's input copies (``in/<name>``), or JobNotFound. Traversal-safe:
    only files the job lists in ``inputs`` are served."""
    _safe_name(name)
    rel = f"in/{name}"
    if rel not in (getattr(job, "inputs", None) or {}).values():
        have = ", ".join(sorted(v[3:] for v in (getattr(job, "inputs", None) or {}).values())) or "no inputs"
        raise JobNotFound(f"job {job.id} has no input {name}; it has {have}")
    return Path(engine.job_dir(job.id)) / rel


async def _copy_local(app: Any, service: str, job_id: str, name: str, is_input: bool, dest: Path, max_bytes: int,
                      uri: str) -> Path:
    state = getattr(app, "state", None)
    _safe_name(service, "service name")
    if state is None or not hasattr(state, service):
        raise InputError(f"{uri}: there is no {service!r} service here")
    engine = getattr(state, service)
    if engine is None:
        raise ServiceStopped(f"{uri}: the {service} service is switched off")
    if not hasattr(engine, "job_dir") or not hasattr(engine, "get"):
        raise InputError(f"{uri}: the {service} service doesn't keep jobs")
    job = engine.get(job_id)
    if is_input:
        src = job_input_path(engine, job, name)
    else:
        if job.status != "done":
            raise JobConflict(f"{uri}: that job is {job.status}, not done")
        if name not in job.files:
            raise JobNotFound(f"{uri}: that job has no {name}; it has {', '.join(job.files) or 'no files'}")
        src = Path(engine.job_dir(job_id)) / name
    size = src.stat().st_size
    if size > max_bytes:
        raise TooLargeError(f"{uri} is {size} bytes; the limit is {max_bytes}")
    path = _suffix_for(dest, name)
    await asyncio.to_thread(shutil.copyfile, src, path)
    return path


# ---------------------------------------------------------------------------- the router


def job_router(service_id: str, get_engine: Callable[[Any], JobEngine | None], *,
               live: Callable[[Any], LiveSession] | None = None) -> APIRouter:
    """The standard job API for one service (see the module docstring). ``get_engine(request_or_ws)``
    returns the running engine or None; ``live(engine)`` makes a :class:`LiveSession` for the socket."""
    prefix = f"/v1/{service_id}"
    rest = APIRouter(prefix=prefix, tags=[service_id], dependencies=[Depends(require_api_key)])

    def engine_for(conn: Any) -> JobEngine:
        engine = get_engine(conn)
        if engine is None:
            raise ServiceStopped(f"the {service_id} service is switched off")
        return engine

    async def json_body(request: Request) -> dict[str, Any]:
        raw = await request.body()
        if not raw.strip():
            return {}
        try:
            body = json.loads(raw)
        except ValueError:
            raise InputError("the body must be JSON") from None
        if not isinstance(body, dict):
            raise InputError("the body must be a JSON object")
        return body

    @rest.get("/schema", summary="What this service takes and makes")
    async def schema(request: Request) -> dict[str, Any]:
        return {**engine_for(request).schema(), "live": live is not None}

    @rest.post("/jobs", status_code=202, summary="Queue a job (JSON params; file inputs as URIs)")
    async def create_job(request: Request) -> dict[str, Any]:
        engine = engine_for(request)
        job = await engine.submit(await json_body(request))
        return engine.public(job)

    @rest.post("/jobs/form", status_code=202, summary="Queue a job from a multipart form (params + files)")
    async def create_job_form(request: Request) -> dict[str, Any]:
        engine = engine_for(request)
        try:
            form = await request.form()
        except Exception as exc:  # noqa: BLE001 - malformed multipart
            raise InputError(f"could not read the form: {exc}") from None
        params: dict[str, Any] = {}
        raw = form.get("params")
        if isinstance(raw, str) and raw.strip():
            try:
                params = json.loads(raw)
            except ValueError:
                raise InputError("the params field must be JSON") from None
            if not isinstance(params, dict):
                raise InputError("the params field must be a JSON object")
        uploads: dict[str, tuple[str, bytes]] = {}
        for name, value in form.multi_items():
            if name == "params":
                continue
            if hasattr(value, "read"):
                data = await value.read()
                if len(data) > engine.max_input_bytes:
                    raise TooLargeError(f"{name} is {len(data)} bytes; the limit is {engine.max_input_bytes}")
                uploads[name] = (getattr(value, "filename", "") or "", data)
            elif isinstance(value, str) and value != "" and name not in params:
                params[name] = value  # plain fields are params too (curl -F seed=3)
        job = await engine.submit(params, uploads)
        return engine.public(job)

    @rest.get("/jobs", summary="Recent jobs, newest first")
    async def list_jobs(request: Request, limit: int = Query(50, ge=1, le=500)) -> dict[str, Any]:
        engine = engine_for(request)
        return {"jobs": engine.list(limit), "queued": len(engine.queue)}

    @rest.get("/jobs/{job_id}", summary="One job's status, stage, progress and files")
    async def get_job(request: Request, job_id: str) -> dict[str, Any]:
        engine = engine_for(request)
        return engine.public(engine.get(job_id))

    @rest.get("/jobs/{job_id}/in/{name}", summary="A job's own copy of one of its inputs")
    async def job_input(request: Request, job_id: str, name: str) -> FileResponse:
        engine = engine_for(request)
        path = job_input_path(engine, engine.get(job_id), name)
        if not path.is_file():
            raise JobNotFound(f"job {job_id}'s input {name} is gone")
        media = mimetypes.guess_type(name)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media, headers={"Cache-Control": "private, max-age=86400"})

    @rest.get("/jobs/{job_id}/{name}", summary="One of a job's files")
    async def job_file(request: Request, job_id: str, name: str, download: bool = False) -> FileResponse:
        engine = engine_for(request)
        job = engine.get(job_id)
        path = engine.job_dir(job) / name
        if name not in job.files or not path.is_file():
            raise JobNotFound(f"job {job_id} has no {name}; it has {', '.join(job.files) or 'no files yet'}")
        media = engine.files.get(name) or mimetypes.guess_type(name)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media, headers={"Cache-Control": "private, max-age=86400"},
                            filename=f"core-{service_id}-{job.id}-{name}" if download else None)

    @rest.post("/jobs/{job_id}/cancel", summary="Cancel a queued or running job")
    async def cancel_job(request: Request, job_id: str) -> dict[str, Any]:
        engine = engine_for(request)
        return engine.public(await engine.cancel(job_id))

    @rest.delete("/jobs/{job_id}", summary="Delete a finished job and its files")
    async def delete_job(request: Request, job_id: str) -> dict[str, Any]:
        engine_for(request).delete(job_id)
        return {"deleted": job_id}

    @rest.post("/generate", summary="Queue a job, wait, and answer with its main file", response_class=Response)
    async def generate(request: Request, timeout: float = Query(3600, ge=1, description="Seconds to wait before answering 504")) -> Response:
        engine = engine_for(request)
        job = await engine.submit(await json_body(request))
        try:
            await engine.wait(job, timeout)
        except asyncio.TimeoutError:
            return JSONResponse(status_code=504, content={"error": {"code": "timeout", "message": (
                f"job {job.id} is still {job.status}; poll {prefix}/jobs/{job.id}")}, "job": engine.public(job)})
        if job.status != "done":
            status = 409 if job.status == "cancelled" else 504 if (job.error or {}).get("code") == "timeout" else 502
            return JSONResponse(status_code=status, content={
                "error": job.error or {"code": job.status, "message": job.status}, "job": engine.public(job)})
        name = engine.main_file
        if name not in job.files:
            return JSONResponse(status_code=502, content={"error": {"code": "no_output", "message": (
                f"job {job.id} finished without {name or 'a main file'}")}, "job": engine.public(job)})
        headers = {"X-Core-Job": job.id, "X-Core-Uri": f"core://{service_id}/jobs/{job.id}/{name}",
                   "Cache-Control": "no-store", "X-Core-Time-Ms": str(job.timings.get("job_ms", ""))}
        media = engine.files.get(name) or mimetypes.guess_type(name)[0] or "application/octet-stream"
        return FileResponse(engine.job_dir(job) / name, media_type=media, headers=headers,
                            filename=f"core-{service_id}-{job.id}-{name}")

    @rest.get("/status", summary="Engine state, queue, running jobs and timings")
    async def status(request: Request) -> dict[str, Any]:
        return engine_for(request).info()

    router = APIRouter()
    router.include_router(rest)

    @router.websocket(f"{prefix}/ws")
    async def websocket(ws: WebSocket) -> None:
        if not websocket_authorized(ws):
            await ws.close(code=4401, reason="missing or invalid API key")
            return
        await ws.accept()
        conn = _Connection(ws, service_id, get_engine, live)
        try:
            await conn.run()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            await conn.close()

    return router


class _Connection:
    """One job WebSocket: jobs it submitted or watches, and at most one live session."""

    def __init__(self, ws: WebSocket, service_id: str, get_engine: Callable[[Any], JobEngine | None],
                 live: Callable[[Any], LiveSession] | None) -> None:
        self.ws = ws
        self.service_id = service_id
        self.get_engine = get_engine
        self.live = live
        self.out: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self.watched: dict[str, str | None] = {}  # job id -> the client's ref
        self.watch_all: str | None | bool = False  # the ref of a watch-everything request, or False
        self.mine: set[str] = set()  # jobs submitted here: their "queued" event was the submit reply
        self.hub: EventHub | None = None
        self.sub: Subscription | None = None
        self.forwarder: asyncio.Task | None = None
        self.sender: asyncio.Task | None = None
        self.session: LiveSession | None = None
        self.session_task: asyncio.Task | None = None

    # -- sending -------------------------------------------------------------------

    def send(self, payload: dict[str, Any], ref: Any = None) -> None:
        if ref is not None:
            payload = {**payload, "ref": ref}
        self.out.put_nowait(("text", json.dumps(payload)))

    def error(self, err: dict[str, str], ref: Any = None) -> None:
        self.send({"event": "error", "error": err}, ref)

    async def _send_loop(self) -> None:
        while True:
            kind, data = await self.out.get()
            if kind == "bytes":
                await self.ws.send_bytes(data)
            else:
                await self.ws.send_text(data)

    async def send_binary(self, data: Any) -> None:
        """For live sessions: bytes go as a binary frame, a dict as JSON."""
        if isinstance(data, (bytes, bytearray, memoryview)):
            self.out.put_nowait(("bytes", bytes(data)))
        else:
            self.send(dict(data))

    # -- events --------------------------------------------------------------------

    def engine(self) -> JobEngine:
        engine = self.get_engine(self.ws)
        if engine is None:
            raise ServiceStopped(f"the {self.service_id} service is switched off")
        if engine.hub is not self.hub:  # first use, or the service was restarted
            if self.forwarder is not None:
                self.forwarder.cancel()
            if self.sub is not None:
                self.sub.close()
            self.hub, self.sub = engine.hub, engine.hub.subscribe(None)
            self.forwarder = asyncio.create_task(self._forward(self.sub))
        return engine

    async def _forward(self, sub: Subscription) -> None:
        async for event in sub:
            job_id = event.get("job")
            if event.get("event") == "queued" and job_id in self.mine:
                continue
            if job_id in self.watched:
                self.send(event, self.watched[job_id])
            elif self.watch_all is not False:
                self.send(event, self.watch_all)
            if event.get("event") in FINISHED:
                self.watched.pop(job_id, None)
                self.mine.discard(job_id)

    # -- the socket ----------------------------------------------------------------

    async def run(self) -> None:
        self.sender = asyncio.create_task(self._send_loop())
        while True:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1000))
            if message.get("bytes") is not None:
                await self._binary(message["bytes"])
                continue
            try:
                msg = json.loads(message.get("text") or "")
                if not isinstance(msg, dict):
                    raise ValueError
            except ValueError:
                self.error({"code": "invalid_json", "message": "messages must be JSON objects"})
                continue
            ref = msg.get("id")
            try:
                await self.handle(msg, ref)
            except ChsError as exc:
                self.error(exc.to_dict(), ref)
            except Exception as exc:  # noqa: BLE001
                log.exception("%s websocket handler failed", self.service_id)
                self.error({"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"}, ref)

    async def handle(self, msg: dict[str, Any], ref: Any) -> None:
        op = msg.get("op")
        if op == "submit":
            engine = self.engine()
            request = msg.get("request", {})
            if not isinstance(request, dict):
                raise InputError("request must be a JSON object")
            job = await engine.submit(request)
            self.watched[job.id] = ref
            self.mine.add(job.id)
            self.send({"event": "queued", "service": self.service_id, "job": job.id, "info": engine.public(job)}, ref)
        elif op == "watch":
            engine = self.engine()
            job_id = msg.get("job")
            if job_id is None:
                self.watch_all = ref
                self.send({"event": "watching", "service": self.service_id, "job": None}, ref)
                return
            job = engine.get(job_id)
            self.send({"event": "watching", "service": self.service_id, "job": job.id, "info": engine.public(job)}, ref)
            if job.finished_state:  # nothing more will come: say how it ended
                self.send(_final_event(self.service_id, job), ref)
            else:
                self.watched[job.id] = ref
        elif op == "unwatch":
            job_id = msg.get("job")
            if job_id is None:
                self.watch_all = False
            else:
                self.watched.pop(job_id, None)
                self.mine.discard(job_id)
            self.send({"event": "unwatched", "service": self.service_id, "job": job_id}, ref)
        elif op == "cancel":
            engine = self.engine()
            job = await engine.cancel(str(msg.get("job")))
            self.send({"event": "cancelling", "service": self.service_id, "job": job.id, "info": engine.public(job)}, ref)
        elif op == "ping":
            self.send({"event": "pong", "ts": msg.get("ts")}, ref)
        elif op == "open" and self.live is not None:
            engine = self.engine()
            await self._close_session()
            session = self.live(engine)
            payload = await session.open(msg)
            self.session = session
            self.session_task = asyncio.create_task(self._run_session(session))
            self.send({**(payload or {}), "event": "opened", "service": self.service_id}, ref)
        elif op == "close" and self.live is not None:
            was_open = self.session is not None
            await self._close_session()
            self.send({"event": "closed", "service": self.service_id, "was_open": was_open}, ref)
        elif self.session is not None:
            reply = await self.session.message(msg)
            if reply is not None:
                self.send(reply, ref)
        else:
            known = "submit, watch, unwatch, cancel, ping" + (", open, close" if self.live else "")
            raise InputError(f"unknown op {op!r}; use {known}" + (" (open a session first for live ops)" if self.live else ""))

    async def _binary(self, data: bytes) -> None:
        if self.session is None:
            self.error({"code": "no_session", "message": "binary frames need an open live session"})
            return
        try:
            reply = await self.session.binary(data)
        except ChsError as exc:
            self.error(exc.to_dict())
            return
        if reply is not None:
            self.out.put_nowait(("bytes", bytes(reply)))

    async def _run_session(self, session: LiveSession) -> None:
        try:
            await session.run(self.send_binary)
        except asyncio.CancelledError:
            raise
        except ChsError as exc:
            self.error(exc.to_dict())
        except Exception as exc:  # noqa: BLE001
            log.exception("%s live session failed", self.service_id)
            self.error({"code": "internal_error", "message": f"live session: {type(exc).__name__}: {exc}"})

    async def _close_session(self) -> None:
        session, task = self.session, self.session_task
        self.session, self.session_task = None, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        if session is not None:
            try:
                await session.close()
            except Exception:  # noqa: BLE001
                log.exception("%s live session didn't close cleanly", self.service_id)

    async def close(self) -> None:
        await self._close_session()
        for task in (self.forwarder, self.sender):
            if task is not None:
                task.cancel()
        if self.sub is not None:
            self.sub.close()


def _final_event(service_id: str, job: Job) -> dict[str, Any]:
    event: dict[str, Any] = {"event": job.status, "service": service_id, "job": job.id}
    if job.status == "done":
        event.update(files=list(job.files), urls=job.urls(service_id), uris=job.uris(service_id))
    else:
        event["error"] = job.error
    return event
