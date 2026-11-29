"""Text and/or image to a textured 3D mesh: a job queue in CORE, TRELLIS.2 in a worker process.

Why a separate process
----------------------
TRELLIS.2 wants an older PyTorch than CORE uses and compiled CUDA extensions (o-voxel, FlexGEMM,
CuMesh, nvdiffrast) that are fragile to build on Windows. So it lives in its own environment
(``.venv-mesh``, made by ``setup-mesh.cmd``) and CORE runs ``worker.py`` there, talking to it
over HTTP on 127.0.0.1 with a per-start token. Switching the service off ends the process, which
hands back every byte of GPU and system memory it held.

How a job runs
--------------
1. **Input image.** An image on its own goes straight to TRELLIS.2. A prompt on its own is drawn
   first by the Image generation service (FLUX.2 klein), wrapped in a template that asks for one
   centred object on a plain background. A prompt *and* an image asks klein to edit the image
   first ("the same chair, in brass"). Either way the picture TRELLIS.2 was given is kept as
   ``input.png``, because when a mesh comes out wrong that picture is usually why.
2. **TRELLIS.2** in the worker: background removal and crop (``prepared.png``), sparse structure,
   shape and texture sampling, decoding, then GLB export with PBR textures (``model.glb``).

One job runs at a time; the rest wait in a queue. Every job keeps its files in
``<data_dir>/mesh/<job id>/`` and survives restarts; the oldest finished jobs are pruned past
``CHS_MESH_KEEP_JOBS``.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import logging
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from ..config import ROOT, Settings
from ..errors import ChsError, InputError, NotReadyError, QueueFullError, TooLargeError
from ..gpu import Timings, gb
from ..services import ServiceStopped
from .worker import RECYCLE_EXIT

log = logging.getLogger("chs_server.mesh")
worker_log = logging.getLogger("chs_server.mesh.worker")
# httpx logs every request at INFO; the engine asks the worker for its status every second.
logging.getLogger("httpx").setLevel(logging.WARNING)

WORKER_SCRIPT = Path(__file__).resolve().parent / "worker.py"
EVENT_PREFIX = "@@core "
RESOLUTIONS = {"512": "512", "1024": "1024_cascade", "1536": "1536_cascade"}
TEXTURE_SIZES = (512, 1024, 2048, 4096)
FILES = {"model.glb": "model/gltf-binary", "input.png": "image/png", "prepared.png": "image/png",
         "upload.png": "image/png"}
IMAGE_SHARE = 0.06  # of the progress bar, when klein draws the input first


class JobNotFound(ChsError):
    status_code = 404
    code = "job_not_found"


class JobConflict(ChsError):
    status_code = 409
    code = "job_conflict"


class WorkerFailed(ChsError):
    status_code = 502
    code = "worker_failed"


# ---------------------------------------------------------------------------- inputs


def decode_input_image(data: bytes, settings: Settings):
    """Open an uploaded image, keeping its alpha channel: TRELLIS.2 uses it instead of removing the
    background itself. Very large images are scaled down (TRELLIS.2 works at 1024 px anyway)."""
    from PIL import Image, UnidentifiedImageError

    if len(data) > settings.max_image_bytes:
        raise TooLargeError(f"image is {len(data)} bytes; the limit is {settings.max_image_bytes}")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InputError(f"could not decode image: {exc}") from None
    alpha = image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info)
    image = image.convert("RGBA" if alpha else "RGB")
    if max(image.size) > 2048:
        image.thumbnail((2048, 2048), Image.LANCZOS)
    return image


def decode_input_b64(value: str, settings: Settings):
    try:
        data = base64.b64decode(str(value).split(",", 1)[-1], validate=True)
    except (binascii.Error, ValueError):
        raise InputError("image must be a base64 string (a data: URL is fine)") from None
    return decode_input_image(data, settings)


def build_prompt(template: str, prompt: str) -> str:
    return template.replace("{prompt}", prompt) if "{prompt}" in template else f"{prompt}. {template}"


# ---------------------------------------------------------------------------- jobs


@dataclass
class MeshJob:
    id: str
    created: float
    mode: str  # image | text | text+image
    prompt: str | None
    params: dict[str, Any]
    status: str = "queued"  # queued | running | done | failed | cancelled
    stage: str | None = None
    progress: float = 0.0
    error: dict[str, str] | None = None
    started: float | None = None
    finished: float | None = None
    image_prompt: str | None = None  # the prompt klein actually drew, template included
    timings: dict[str, float] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)
    cancel_requested: bool = False
    done: asyncio.Event | None = field(default=None, repr=False, compare=False)

    SAVED = ("id", "created", "mode", "prompt", "params", "status", "stage", "progress", "error", "started", "finished",
             "image_prompt", "timings", "stats", "files")

    @property
    def finished_state(self) -> bool:
        return self.status in ("done", "failed", "cancelled")

    def to_json(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.SAVED}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "MeshJob":
        return cls(**{k: data[k] for k in cls.SAVED if k in data})

    def public(self, queue_position: int | None = None) -> dict[str, Any]:
        out = self.to_json()
        base = f"/v1/mesh/jobs/{self.id}"
        out["urls"] = {name: f"{base}/{name}" for name in self.files}
        out["queue_position"] = queue_position
        if self.started:
            out["elapsed_s"] = round((self.finished or time.time()) - self.started, 1)
        return out


# ---------------------------------------------------------------------------- the worker process


class WorkerProcess:
    """Starts ``worker.py`` in the TRELLIS.2 environment, passes its output to the log, and talks to it."""

    def __init__(self, settings: Settings, on_event: Callable[[dict[str, Any]], None],
                 on_exit: Callable[[int | None], None]) -> None:
        self.settings = settings
        self.on_event = on_event
        self.on_exit = on_exit
        self.token = secrets.token_urlsafe(24)
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.pid: int | None = None
        self.client: httpx.AsyncClient | None = None
        self.tail: deque[str] = deque(maxlen=40)
        self.returncode: int | None = None
        self._listening: asyncio.Future | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.stopping = False

    @property
    def mock(self) -> bool:
        return self.settings.mesh_use_mock

    def python(self) -> str:
        s = self.settings
        if self.mock:
            return sys.executable
        if s.mesh_python:
            return s.mesh_python
        venv = ROOT / ".venv-mesh"
        return str(venv / "Scripts" / "python.exe") if os.name == "nt" else str(venv / "bin" / "python")

    def command(self) -> list[str]:
        s = self.settings
        cmd = [self.python(), "-u", str(WORKER_SCRIPT), "--port", "0", "--parent-pid", str(os.getpid()), "--model", s.mesh_model,
               "--device", s.mesh_device, "--attn-backend", s.mesh_attn_backend, "--low-vram", "1" if s.mesh_low_vram else "0",
               "--memory-fraction", str(s.gpu_memory_fraction if 0 < s.gpu_memory_fraction < 1 else 0)]
        if s.mesh_trellis_dir:
            cmd += ["--trellis-dir", s.mesh_trellis_dir]
        if self.mock:
            cmd += ["--mock", "--mock-delay", str(s.mesh_mock_delay_s)]
        return cmd

    def environment(self) -> dict[str, str]:
        s = self.settings
        env = dict(os.environ)
        if not self.mock:
            for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):  # CORE's environment, not the worker's
                env.pop(name, None)
        env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "HF_HOME": s.hf_home,
                    "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_DISABLE": "1",
                    # Windows without Developer Mode: the HF cache copies files instead of linking them, which is fine
                    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
                    "CORE_WORKER_TOKEN": self.token})
        if s.mesh_hf_token:
            env["HF_TOKEN"] = s.mesh_hf_token
        return env

    async def start(self) -> None:
        python = self.python()
        if not self.mock and not Path(python).exists():
            raise FileNotFoundError(
                f"No TRELLIS.2 environment at {python}. Run setup-mesh.cmd once (it makes .venv-mesh and builds "
                "TRELLIS.2's extensions), or point CHS_MESH_PYTHON at a Python that has TRELLIS.2 installed. "
                "CHS_MESH_MOCK=true tries the service without it.")
        if not self.mock and self.settings.mesh_trellis_dir and not Path(self.settings.mesh_trellis_dir).exists():
            raise FileNotFoundError(f"No TRELLIS.2 checkout at {self.settings.mesh_trellis_dir}. Run setup-mesh.cmd, "
                                    "or set CHS_MESH_TRELLIS_DIR.")
        self._loop = asyncio.get_running_loop()
        self._listening = self._loop.create_future()
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        log.info("starting the TRELLIS.2 worker: %s", " ".join(self.command()[:3]) + " …")
        # stdin is NUL, not a pipe: the worker watches CORE's pid instead (a thread blocked reading a pipe can
        # freeze other threads' subprocess calls on Windows).
        self.proc = subprocess.Popen(self.command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, env=self.environment(), cwd=str(ROOT), **kwargs)
        self.pid = self.proc.pid
        threading.Thread(target=self._read, name="mesh-worker-output", daemon=True).start()
        try:
            self.port = await asyncio.wait_for(asyncio.shield(self._listening), self.settings.mesh_start_timeout_s)
        except asyncio.TimeoutError:
            await self.stop()
            raise RuntimeError(f"the TRELLIS.2 worker didn't start within {self.settings.mesh_start_timeout_s:.0f} s"
                               + self._tail_text()) from None
        except RuntimeError as exc:  # exited before listening
            raise RuntimeError(f"{exc}{self._tail_text()}") from None
        self.client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}", trust_env=False,
                                        headers={"X-Worker-Token": self.token}, timeout=httpx.Timeout(10.0))
        log.info("TRELLIS.2 worker is up (pid %s, port %s%s)", self.pid, self.port, ", mock" if self.mock else "")

    def _tail_text(self) -> str:
        lines = [line for line in self.tail if line.strip()][-8:]
        return (". Last output:\n" + "\n".join(lines)) if lines else ""

    def _read(self) -> None:
        """Runs on a thread: worker output -> CORE's log, and events -> the engine."""
        assert self.proc is not None and self.proc.stdout is not None
        loop = self._loop
        for raw in iter(self.proc.stdout.readline, b""):
            text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            line = text.split("\r")[-1].rstrip()  # progress bars redraw with carriage returns
            if not line:
                continue
            if line.startswith(EVENT_PREFIX):
                try:
                    event = json.loads(line[len(EVENT_PREFIX):])
                except ValueError:
                    worker_log.warning("unreadable worker event: %s", line)
                    continue
                if loop is not None and not loop.is_closed():
                    loop.call_soon_threadsafe(self._event, event)
                continue
            self.tail.append(line)
            lowered = line.lower()
            level = logging.WARNING if ("error" in lowered or "traceback" in lowered or "warning" in lowered) else logging.INFO
            worker_log.log(level, "%s", line)
        code = self.proc.wait()
        self.returncode = code
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._exited, code)

    def _event(self, event: dict[str, Any]) -> None:
        if event.get("event") == "listening" and self._listening is not None and not self._listening.done():
            self._listening.set_result(int(event["port"]))
        self.on_event(event)

    def _exited(self, code: int | None) -> None:
        if self._listening is not None and not self._listening.done():
            self._listening.set_exception(RuntimeError(f"the TRELLIS.2 worker exited with code {code} while starting"))
        if not self.stopping:
            log.error("the TRELLIS.2 worker exited unexpectedly (code %s)%s", code, self._tail_text())
        self.on_exit(code)

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    async def get(self, path: str) -> dict[str, Any]:
        assert self.client is not None
        r = await self.client.get(path)
        return r.json()

    async def post(self, path: str, body: dict[str, Any] | None = None, timeout: float | None = 10.0) -> httpx.Response:
        assert self.client is not None
        return await self.client.post(path, json=body or {}, timeout=httpx.Timeout(timeout, connect=5.0))

    async def stop(self) -> None:
        self.stopping = True
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None and self.client is not None:
            try:
                await self.post("/shutdown", timeout=3.0)
            except (httpx.HTTPError, OSError):
                pass
        try:
            await asyncio.to_thread(proc.wait, 10)
        except subprocess.TimeoutExpired:
            log.warning("the TRELLIS.2 worker didn't exit; killing it")
            proc.kill()
            await asyncio.to_thread(proc.wait, 10)
        for stream in (proc.stdin,):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass
        if self.client is not None:
            await self.client.aclose()
            self.client = None


# ---------------------------------------------------------------------------- the engine


class MeshEngine:
    def __init__(self, settings: Settings, app: Any = None) -> None:
        self.settings = settings
        self.app = app
        self.state = "stopped"  # starting | loading | ready | error | stopped
        self.error: str | None = None
        self.mock = settings.mesh_use_mock
        self.root = settings.mesh_path
        self.jobs: OrderedDict[str, MeshJob] = OrderedDict()
        self.queue: deque[str] = deque()
        self.running: MeshJob | None = None
        self.worker: WorkerProcess | None = None
        self.worker_status: dict[str, Any] = {}
        self.timings = Timings(maxlen=128)
        self.jobs_total = 0
        self.restarts = 0
        self._wake: asyncio.Event | None = None
        self._poll_now = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self._closing = False
        self._was_ready = False
        self.load_step: str | None = None
        self.load_started: float | None = None
        self._recycling = False
        self.recycles = 0

    # -- lifecycle --------------------------------------------------------------

    async def start(self) -> None:
        self._wake = asyncio.Event()
        self._poll_now = asyncio.Event()
        self._closing = False
        self.root.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(self._load_history)
        self.state = "starting"
        await self._start_worker()
        self._tasks = [asyncio.create_task(self._run(), name="mesh-runner"),
                       asyncio.create_task(self._poll(), name="mesh-poller")]

    async def _start_worker(self) -> None:
        self.load_started, self.load_step = time.time(), "starting the worker"
        self.worker = WorkerProcess(self.settings, self._on_event, self._on_exit)
        try:
            await self.worker.start()
        except Exception as exc:
            self.state, self.error = "error", str(exc)
            raise
        self.state = "loading"

    async def stop(self) -> None:
        self._closing = True
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._tasks = []
        if self.worker is not None:
            await self.worker.stop()
            self.worker = None
        for job in list(self.jobs.values()):
            if not job.finished_state:
                self._finish(job, "failed", error={"code": "service_stopped", "message": "the mesh service was switched off"})
        self.queue.clear()
        self.state = "stopped"

    def _on_event(self, event: dict[str, Any]) -> None:
        if event.get("versions"):
            self.worker_status = {**self.worker_status, "versions": event["versions"]}
        if event.get("event") == "step":
            self.load_step = event.get("step")
        if event.get("event") == "recycling":
            self._recycling = True
        if event.get("event") == "state":
            state = event.get("state")
            if state in ("loading", "ready", "error"):
                self.state, self.error = state, event.get("error")
                if state == "ready":
                    self._was_ready = True
                    log.info("TRELLIS.2 is ready%s", " (mock)" if self.mock else "")
                    if self._wake:
                        self._wake.set()
                elif state == "error":
                    log.error("TRELLIS.2 failed to load: %s", self.error)

    def _on_exit(self, code: int | None) -> None:
        if self._closing or (self.worker is not None and self.worker.stopping):
            return  # we stopped it on purpose
        if code == RECYCLE_EXIT or self._recycling:
            # The worker left on purpose after a CUDA error (its GPU context can't be trusted); not a crash.
            self._recycling = False
            self.recycles += 1
            log.info("restarting the TRELLIS.2 worker with a fresh GPU context")
            self.state, self.error = "loading", None
            self.load_started, self.load_step = time.time(), "restarting after a GPU error"
            self._tasks.append(asyncio.create_task(self._restart_worker(delay=0.2), name="mesh-restart"))
            return
        tail = self.worker._tail_text() if self.worker else ""
        self.state = "error"
        self.error = f"the TRELLIS.2 worker exited unexpectedly (code {code}){tail}"
        if self._was_ready and self.restarts < 3:
            # It worked before, so this is a crash rather than a setup problem: start it again.
            self.restarts += 1
            log.warning("restarting the TRELLIS.2 worker (restart %d of 3)", self.restarts)
            self._tasks.append(asyncio.create_task(self._restart_worker(), name="mesh-restart"))

    async def _give_up_loading(self) -> None:
        minutes = (time.time() - (self.load_started or time.time())) / 60
        message = (f"TRELLIS.2 was still loading after {minutes:.0f} min (last step: {self.load_step}). The worker's lines "
                   "in this service's Logs tab show where it stopped. Switch the service off and on to try again, or raise "
                   "CHS_MESH_LOAD_TIMEOUT_S if a first download is just slow.")
        log.error("%s", message)
        self._closing = True  # an intended stop: not a crash to restart from
        if self.worker is not None:
            await self.worker.stop()
        self._closing = False
        self.state, self.error = "error", message

    async def _restart_worker(self, delay: float = 2.0) -> None:
        await asyncio.sleep(delay)
        if self._closing:
            return
        if self.worker is not None:
            await self.worker.stop()
        try:
            await self._start_worker()
        except Exception:  # noqa: BLE001
            log.exception("the TRELLIS.2 worker failed to restart")

    async def _poll(self) -> None:
        while True:
            if self.running is not None:
                await asyncio.sleep(0.4)
            else:
                self._poll_now.clear()
                try:
                    await asyncio.wait_for(self._poll_now.wait(), 1.5)  # a job starting wakes it early
                except asyncio.TimeoutError:
                    if (task := asyncio.current_task()) is not None and task.cancelling():
                        raise asyncio.CancelledError from None  # a stop() landed in the same tick as the timeout
            w = self.worker
            if w is None or not w.alive or w.client is None:
                continue
            try:
                status = await w.get("/status")
            except (httpx.HTTPError, OSError, ValueError):
                continue
            self.worker_status = status
            if status.get("load_step"):
                self.load_step = status["load_step"]
            if self.state == "loading" and self.load_started and \
                    time.time() - self.load_started > self.settings.mesh_load_timeout_s:
                await self._give_up_loading()
                continue
            if status.get("state") in ("loading", "ready", "error") and status.get("state") != self.state \
                    and not (self.state == "ready" and status.get("state") == "busy"):
                self._on_event({"event": "state", "state": status["state"], "error": status.get("error")})
            job, wjob = self.running, status.get("job")
            if job is not None and wjob and wjob.get("id") == job.id:
                job.stage = wjob.get("stage") or job.stage
                p = float(wjob.get("progress") or 0)
                job.progress = round(IMAGE_SHARE + (1 - IMAGE_SHARE) * p if job.mode != "image" else p, 4)

    # -- history ----------------------------------------------------------------

    def _load_history(self) -> None:
        jobs = []
        for path in self.root.glob("*/job.json"):
            try:
                job = MeshJob.from_json(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError) as exc:
                log.warning("skipping unreadable %s: %s", path, exc)
                continue
            if not job.finished_state:
                job.status, job.error = "failed", {"code": "server_restarted", "message": "the server stopped before this job finished"}
                job.finished = job.finished or time.time()
                self._save(job)
            jobs.append(job)
        jobs.sort(key=lambda j: j.created)
        self.jobs = OrderedDict((j.id, j) for j in jobs)
        self._prune()

    def job_dir(self, job: MeshJob | str) -> Path:
        return self.root / (job if isinstance(job, str) else job.id)

    def _save(self, job: MeshJob) -> None:
        d = self.job_dir(job)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(job.to_json(), indent=1), encoding="utf-8")
        os.replace(tmp, d / "job.json")

    def _prune(self) -> None:
        keep = max(1, self.settings.mesh_keep_jobs)
        finished = [j for j in self.jobs.values() if j.finished_state]
        for job in finished[: max(0, len(self.jobs) - keep)]:
            self.jobs.pop(job.id, None)
            shutil.rmtree(self.job_dir(job), ignore_errors=True)

    # -- the API ----------------------------------------------------------------

    def get(self, job_id: str) -> MeshJob:
        job = self.jobs.get(job_id)
        if job is None:
            raise JobNotFound(f"no mesh job {job_id!r}")
        return job

    def position(self, job: MeshJob) -> int | None:
        try:
            return list(self.queue).index(job.id) + 1
        except ValueError:
            return None

    def public(self, job: MeshJob) -> dict[str, Any]:
        out = job.public(self.position(job))
        if job.status == "queued" and self.state != "ready":
            out["waiting_for"] = f"TRELLIS.2 is {self.state}" + (f": {self.load_step}" if self.state == "loading" and self.load_step else "")
        return out

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        return [self.public(j) for j in reversed(list(self.jobs.values())[-limit:])]

    def image_engine(self) -> Any:
        return getattr(self.app.state, "imagegen", None) if self.app is not None else None

    def submit(self, *, prompt: str | None, image: Any, options: dict[str, Any]) -> MeshJob:
        """Validate and queue a job. ``image`` is a decoded PIL image (or None)."""
        s = self.settings
        if self.state in ("stopped", "error"):
            raise NotReadyError(f"the mesh service is {self.state}" + (f": {self.error}" if self.error else ""))
        prompt = (prompt or "").strip()[:2000] or None
        if not prompt and image is None:
            raise InputError("send a prompt, an image, or both")
        if prompt:
            klein = self.image_engine()
            if klein is None:
                raise ServiceStopped("a prompt is drawn into a picture by the Image generation service first, and it's "
                                     "switched off. Switch on Image generation, or send an image.")
        pending = len(self.queue) + (1 if self.running else 0)
        if pending >= s.mesh_max_queue:
            raise QueueFullError(f"{pending} mesh jobs are already waiting; the limit is {s.mesh_max_queue}")
        params = self._params(options)
        job = MeshJob(id=uuid.uuid4().hex[:12], created=time.time(),
                      mode="text+image" if prompt and image is not None else "text" if prompt else "image",
                      prompt=prompt, params=params)
        job.done = asyncio.Event()
        d = self.job_dir(job)
        d.mkdir(parents=True, exist_ok=True)
        if image is not None:
            image.save(d / "upload.png")
            job.files.append("upload.png")
            if job.mode == "image":
                shutil.copyfile(d / "upload.png", d / "input.png")
                job.files.append("input.png")
        self._save(job)
        self.jobs[job.id] = job
        self.queue.append(job.id)
        self._prune()
        log.info("mesh job %s queued (%s, %s)", job.id, job.mode, params["resolution"])
        if self._wake:
            self._wake.set()
        return job

    def _params(self, o: dict[str, Any]) -> dict[str, Any]:
        s = self.settings
        try:
            resolution = str(o.get("resolution") or s.mesh_resolution)
            if resolution not in RESOLUTIONS:
                raise InputError("resolution must be 512, 1024 or 1536")
            seed = o.get("seed")
            seed = secrets.randbelow(2 ** 31) if seed is None else int(seed) & 0x7FFFFFFF
            texture = int(o.get("texture_size") or s.mesh_texture_size)
            if texture not in TEXTURE_SIZES:
                raise InputError("texture_size must be 512, 1024, 2048 or 4096")
            decimation = int(o.get("decimation_target") or s.mesh_decimation_target)
            if not 10_000 <= decimation <= 2_000_000:
                raise InputError("decimation_target must be between 10000 and 2000000")
            steps = o.get("steps")
            if steps is not None and not 1 <= int(steps) <= 50:
                raise InputError("steps must be between 1 and 50")
            image_size = int(o.get("image_size") or s.mesh_image_size)
            image_size = max(256, min(s.image_max_side, image_size // 16 * 16))
        except (TypeError, ValueError) as exc:
            raise InputError(f"bad parameter: {exc}") from None
        return {"resolution": resolution, "pipeline_type": RESOLUTIONS[resolution], "seed": seed,
                "image_seed": int(o["image_seed"]) & 0x7FFFFFFF if o.get("image_seed") is not None else seed,
                "steps": int(steps) if steps is not None else None, "texture_size": texture,
                "decimation_target": decimation, "remesh": bool(o.get("remesh", s.mesh_remesh)),
                "image_size": image_size, "raw_prompt": bool(o.get("raw_prompt", False))}

    async def cancel(self, job_id: str) -> MeshJob:
        job = self.get(job_id)
        if job.finished_state:
            return job
        job.cancel_requested = True
        if job.id in self.queue:
            self.queue.remove(job.id)
            self._finish(job, "cancelled")
        elif job is self.running and self.worker is not None and self.worker.alive:
            try:
                await self.worker.post("/cancel", timeout=5.0)
            except (httpx.HTTPError, OSError):
                pass
        return job

    def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        if not job.finished_state:
            raise JobConflict("cancel the job before deleting it")
        self.jobs.pop(job.id, None)
        shutil.rmtree(self.job_dir(job), ignore_errors=True)

    async def wait(self, job: MeshJob, timeout: float | None = None) -> MeshJob:
        if not job.finished_state and job.done is not None:
            await asyncio.wait_for(job.done.wait(), timeout)
        return job

    # -- running jobs -----------------------------------------------------------

    def _finish(self, job: MeshJob, status: str, error: dict[str, str] | None = None) -> None:
        job.status, job.error, job.finished = status, error, time.time()
        if status == "done":
            job.progress, job.stage = 1.0, "done"
        self._save(job)
        if job.done is not None:
            job.done.set()

    async def _run(self) -> None:
        assert self._wake is not None
        while True:
            if not self.queue or self.state != "ready":
                self._wake.clear()
                if self.queue and self.state in ("loading", "starting"):
                    await asyncio.sleep(0.5)  # the model is still loading; jobs wait for it
                    continue
                if self.queue and self.state == "error" and not self._restarting():
                    for job_id in list(self.queue):
                        self.queue.remove(job_id)
                        self._finish(self.jobs[job_id], "failed", error={"code": "worker_error",
                                                                         "message": self.error or "TRELLIS.2 isn't running"})
                    continue
                try:
                    await asyncio.wait_for(self._wake.wait(), 1.0)
                except asyncio.TimeoutError:
                    if (task := asyncio.current_task()) is not None and task.cancelling():
                        raise asyncio.CancelledError from None  # a stop() landed in the same tick as the timeout
                continue
            job = self.jobs.get(self.queue.popleft())
            if job is None or job.finished_state:
                continue
            self.running = job
            self._poll_now.set()
            try:
                await self._run_job(job)
            except asyncio.CancelledError:
                raise
            except ChsError as exc:
                self._finish(job, "cancelled" if exc.code == "cancelled" else "failed", error=exc.to_dict())
            except Exception as exc:  # noqa: BLE001
                log.exception("mesh job %s failed", job.id)
                self._finish(job, "failed", error={"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"})
            finally:
                self.running = None
            if job.status != "done":
                log.info("mesh job %s %s: %s", job.id, job.status, (job.error or {}).get("message", ""))

    def _restarting(self) -> bool:
        return any(t.get_name() == "mesh-restart" and not t.done() for t in self._tasks)

    async def _run_job(self, job: MeshJob) -> None:
        job.status, job.started, job.progress = "running", time.time(), 0.0
        self._save(job)
        d = self.job_dir(job)
        t0 = time.perf_counter()
        if job.mode != "image":
            job.stage = "image"
            await self._draw_input(job, d)
            job.progress = IMAGE_SHARE
        if job.cancel_requested:
            self._finish(job, "cancelled")
            return
        w = self.worker
        if w is None or not w.alive:
            raise WorkerFailed(self.error or "the TRELLIS.2 worker isn't running")
        s = self.settings
        p = job.params
        body = {"job_id": job.id, "image_path": str(d / "input.png"), "out_dir": str(d), "seed": p["seed"],
                "pipeline_type": p["pipeline_type"], "steps": p["steps"], "texture_size": p["texture_size"],
                "decimation_target": p["decimation_target"], "remesh": p["remesh"], "webp": s.mesh_webp_textures,
                "min_free_gb": s.mesh_min_free_gb}
        try:
            r = await w.post("/run", body, timeout=s.mesh_job_timeout_s)
        except (httpx.HTTPError, OSError) as exc:
            if job.cancel_requested:
                raise _cancelled() from None
            raise WorkerFailed(f"lost the TRELLIS.2 worker during the job ({type(exc).__name__}: {exc})"
                               + (w._tail_text() if w else "")) from None
        data = r.json()
        if r.status_code != 200:
            err = data.get("error") or {}
            if err.get("code") == "cancelled":
                raise _cancelled()
            raise _worker_error(err.get("code") or "job_failed", err.get("message") or f"worker answered {r.status_code}")
        for name in ("prepared.png", "model.glb"):
            if (d / name).exists() and name not in job.files:
                job.files.append(name)
        job.timings.update({k: v for k, v in (data.get("timings") or {}).items()})
        job.timings["job_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        job.stats = data.get("stats") or {}
        self.jobs_total += 1
        self.timings.add(job_ms=job.timings["job_ms"], trellis_ms=job.timings.get("total_ms"))
        self._finish(job, "done")
        log.info("mesh job %s done in %.1f s: %s vertices, %s faces", job.id, job.timings["job_ms"] / 1000,
                 job.stats.get("vertices"), job.stats.get("faces"))

    async def _draw_input(self, job: MeshJob, d: Path) -> None:
        """FLUX.2 klein draws (text) or edits (text + image) the picture TRELLIS.2 will lift into 3D."""
        from ..imagegen.engine import default_params, parse_params

        klein = self.image_engine()
        if klein is None:
            raise ServiceStopped("the Image generation service was switched off; it draws the picture for a prompt")
        if klein.state != "ready":
            deadline = time.monotonic() + 600
            while klein.state in ("loading", "warming_up") and time.monotonic() < deadline:
                await asyncio.sleep(0.5)
        s = self.settings
        p = job.params
        if p["raw_prompt"]:
            text = job.prompt or ""
        else:
            text = build_prompt(s.mesh_edit_prompt if job.mode == "text+image" else s.mesh_text_prompt, job.prompt or "")
        job.image_prompt = text
        refs = []
        if job.mode == "text+image":
            from PIL import Image

            with Image.open(d / "upload.png") as im:
                refs = [im.convert("RGB")]
        params = parse_params(default_params(s), {"prompt": text, "seed": p["image_seed"], "width": p["image_size"],
                                                  "height": p["image_size"], "format": "png"}, s)
        t0 = time.perf_counter()
        rendered = await klein.generate(params, refs)
        (d / "input.png").write_bytes(rendered.data)
        if "input.png" not in job.files:
            job.files.append("input.png")
        job.timings["image_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        self._save(job)

    # -- reporting --------------------------------------------------------------

    def gpu_bytes(self) -> int:
        mem = (self.worker_status or {}).get("memory") or {}
        return int(mem.get("reserved_bytes") or 0)

    def info(self) -> dict[str, Any]:
        st = self.worker_status or {}
        mem = st.get("memory") or {}
        w = self.worker
        counts: dict[str, int] = {}
        for j in self.jobs.values():
            counts[j.status] = counts.get(j.status, 0) + 1
        return {
            "state": self.state, "error": self.error, "mock": self.mock, "model": self.settings.mesh_model,
            "load_step": self.load_step if self.state in ("starting", "loading") else None,
            "loading_for_s": round(time.time() - self.load_started, 1) if self.load_started and self.state in ("starting", "loading") else None,
            "low_vram": self.settings.mesh_low_vram,
            "worker": {"pid": w.pid if w else None, "port": w.port if w else None, "alive": bool(w and w.alive),
                       "python": w.python() if w else None, "restarts": self.restarts, "fresh_starts_after_gpu_errors": self.recycles, "versions": st.get("versions"),
                       "uptime_s": st.get("uptime_s")},
            "running": self.public(self.running) if self.running else None,
            "queued": len(self.queue), "jobs": counts, "jobs_done_this_run": self.jobs_total,
            "timings": self.timings.snapshot(),
            "memory": {"gpu": mem.get("gpu"), "gpu_total_gb": gb(mem.get("total_bytes")), "gpu_free_gb": gb(mem.get("free_bytes")),
                       "worker_reserved_gb": gb(mem.get("reserved_bytes")), "worker_allocated_gb": gb(mem.get("allocated_bytes")),
                       "worker_peak_gb": gb(mem.get("peak_bytes"))} if mem else {},
            "limits": {"resolutions": list(RESOLUTIONS), "texture_sizes": list(TEXTURE_SIZES), "max_queue": self.settings.mesh_max_queue,
                       "image_service": self.image_engine() is not None},
            "defaults": {"resolution": self.settings.mesh_resolution, "texture_size": self.settings.mesh_texture_size,
                         "decimation_target": self.settings.mesh_decimation_target, "remesh": self.settings.mesh_remesh,
                         "image_size": self.settings.mesh_image_size},
        }


def _cancelled() -> ChsError:
    err = ChsError("cancelled")
    err.code, err.status_code = "cancelled", 409
    return err


def _worker_error(code: str, message: str) -> ChsError:
    err = WorkerFailed(message)
    err.code = code
    err.status_code = {"gpu_busy": 503, "out_of_memory": 507, "not_ready": 503, "invalid_request": 400}.get(code, 502)
    return err
