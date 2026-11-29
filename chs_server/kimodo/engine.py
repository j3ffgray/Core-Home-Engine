"""Text prompts to SOMA motion with NVIDIA's Kimodo: a job queue in CORE, Kimodo in a worker process.

Why a worker process
--------------------
Kimodo wants its own PyTorch and packages (and a ~16 GB Llama-3-based text encoder), so it lives in its
own environment (``.venv-kimodo``, made by ``setup-kimodo.cmd``) and CORE runs ``worker.py`` there,
talking to it over HTTP on 127.0.0.1 (``chs_server.workerproc``). With ``CHS_KIMODO_MOCK`` (or
``CHS_MOCK``) the worker runs in CORE's own Python with a keyword-driven stand-in generator.

The model
---------
The model is loaded when the service starts, and again by the first job after it was unloaded. After
``CHS_KIMODO_IDLE_UNLOAD_S`` without a job the worker process is stopped, which hands back every byte
of GPU and system memory it held. Loading and each generation take a turn on the GPU
(``chs_server.gpu.lease``). A worker that leaves with exit code 75 after a CUDA error is started again
by the next job.

A job
-----
``encode`` (load the model if needed, encode the prompts), ``sample`` (diffusion, all samples in one
batch), ``export`` (Kimodo's 77-joint SOMA result -> ``core-motion`` on SOMA30, key poses, BVH). Files:
``motion.npz`` (sample 0) and ``motion_<i>.npz``, ``keys.json`` (``core-posekeys``), ``motion.bvh`` when
asked, and ``kimodo.npz`` (Kimodo's own output for sample 0; ``kimodo_<i>.npz`` for the others) when real.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .. import gpu
from ..errors import ChsError, InputError
from ..jobs import JobCancelled, JobContext, JobEngine
from ..motion.formats import motion_to_bvh, save_motion, save_posekeys
from ..workerkit import RECYCLE_EXIT
from ..workerproc import WorkerProcess
from .convert import FPS, extract_keys, kimodo_to_motion
from .settings import KimodoSettings

WORKER_SCRIPT = Path(__file__).resolve().parent / "worker.py"
MAX_SAMPLES = 4
DEFAULT_DURATION_S = 5.0
# Kimodo's constraint sets (kimodo.constraints), by their JSON "type"
CONSTRAINT_TYPES = ("root2d", "fullbody", "end-effector", "left-hand", "right-hand", "left-foot", "right-foot")
# The job's progress bar: loading/encoding, sampling, export
ENCODE_SHARE, SAMPLE_END = 0.15, 0.85


class WorkerFailed(ChsError):
    status_code = 502
    code = "worker_failed"


try:  # the shared error, once jobs.py has it
    from ..jobs import WorkerRecycled as _SharedRecycled
except ImportError:
    _SharedRecycled = None

if _SharedRecycled is not None:
    WorkerRecycled = _SharedRecycled
else:
    class WorkerRecycled(WorkerFailed):  # type: ignore[no-redef]
        """The worker went away during the job (it restarts itself after a CUDA error, or crashed); the next job
        starts a fresh one, so the job is worth one retry (the Flows runner does that for this code)."""

        status_code = 503
        code = "worker_recycled"

# Worker answers that come just before it leaves for a fresh process (a CUDA error or out of GPU memory).
RECYCLING_CODES = ("cuda_error", "out_of_memory")


def _recycled(message: str) -> ChsError:
    """A job lost to a worker restart: code ``worker_recycled`` (503), which the Flows runner retries once."""
    try:
        err = WorkerRecycled(message)
    except TypeError:  # a shared class with another constructor
        err = WorkerFailed(message)
    err.code, err.status_code = "worker_recycled", 503
    return err


def _worker_error(code: str, message: str) -> ChsError:
    if code in RECYCLING_CODES:
        return _recycled(message)
    err = WorkerFailed(message)
    err.code = code
    err.status_code = {"gpu_busy": 503, "out_of_memory": 507, "not_ready": 503, "invalid_request": 400,
                       "busy": 409}.get(code, 502)
    return err


# ---------------------------------------------------------------------------- the request


class PromptSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(..., min_length=1, max_length=1000, description="What the person does, e.g. 'A person walks forward.'")
    duration: float | None = Field(None, gt=0, le=60, description="Seconds (default: an equal share of duration_s)")


class KimodoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompts: str | list[PromptSpan | str] = Field(
        ..., description="One text, or a timeline [{text, duration}] whose prompts follow each other with transitions")
    duration_s: float | None = Field(None, gt=0, le=60, description=f"Total length (default {DEFAULT_DURATION_S:.0f} s per prompt)")
    constraints: list[dict[str, Any]] | None = Field(
        None, description="Kimodo constraint sets, as in its constraints.json (root2d, fullbody, end-effector, "
                          "left-hand, right-hand, left-foot, right-foot; frame_indices at 30 fps)")
    num_samples: int = Field(1, ge=1, le=MAX_SAMPLES, description="Variations: motion.npz, motion_1.npz, ...")
    seed: int | None = Field(None, description="Random if left out; the same seed gives the same motion")
    extract_keys: list[float] | Literal["auto"] | None = Field(
        "auto", description='Key poses for keys.json: seconds into the motion, "auto" (settled frames) or null (none)')
    max_keys: int = Field(8, ge=1, le=32)
    keys_min_gap_s: float = Field(1.0, ge=0.1, le=30, description=(
        'Least time between "auto" key poses (MotionBricks makes at least 0.8 s per move between keys)'))
    bvh: bool = Field(False, description="Also write motion.bvh (SOMA30, centimetres)")
    diffusion_steps: int | None = Field(None, ge=1, le=1000, description="Denoising steps (default CHS_KIMODO_DIFFUSION_STEPS)")
    post_processing: bool | None = Field(None, description="Kimodo's foot-skate and constraint clean-up")
    cfg_weight: list[float] | None = Field(None, min_length=2, max_length=2, description="[text, constraint] guidance weights")


def build_timeline(prompts: Any, duration_s: float | None) -> list[dict[str, Any]]:
    """The request's prompts as ``[{text, duration}]``; prompts without a duration share what's left of
    ``duration_s`` (or get the default length each)."""
    items = [prompts] if isinstance(prompts, str) else list(prompts or [])
    spans = []
    for item in items:
        if isinstance(item, str):
            spans.append({"text": item, "duration": None})
        else:
            spans.append({"text": item.get("text"), "duration": item.get("duration")})
    if not spans:
        raise InputError("prompts: give one text or a list of {text, duration}")
    for s in spans:
        s["text"] = str(s["text"] or "").strip()
        if not s["text"]:
            raise InputError("prompts: every prompt needs some text")
    given = sum(float(s["duration"]) for s in spans if s["duration"])
    open_spans = [s for s in spans if not s["duration"]]
    if open_spans:
        if duration_s is not None:
            left = float(duration_s) - given
            if left <= 0:
                raise InputError(f"duration_s ({duration_s} s) leaves no time for the prompts without a duration")
            share = left / len(open_spans)
        else:
            share = DEFAULT_DURATION_S
        for s in open_spans:
            s["duration"] = share
    for s in spans:
        s["duration"] = round(float(s["duration"]), 4)
        if s["duration"] < 0.1:
            raise InputError("prompts: each prompt needs at least 0.1 s")
    return spans


def segment_frames(timeline: list[dict[str, Any]], frames: int, fps: float) -> np.ndarray:
    """``[start, end)`` frame ranges of the prompts, fitted to the ``frames`` the model returned."""
    lengths = [max(1, int(round(float(s["duration"]) * fps))) for s in timeline]
    out, start = [], 0
    for n in lengths:
        end = min(frames, start + n)
        if end > start:
            out.append([start, end])
        start = end
    if not out:
        out = [[0, frames]]
    out[-1][1] = frames
    return np.array(out, dtype=np.int32)


# ---------------------------------------------------------------------------- the engine


class KimodoEngine(JobEngine):
    service_id = "kimodo"
    files = {"motion.npz": "application/octet-stream", **{f"motion_{i}.npz": "application/octet-stream" for i in range(1, MAX_SAMPLES)},
             "keys.json": "application/json", "motion.bvh": "text/plain",
             "kimodo.npz": "application/octet-stream", **{f"kimodo_{i}.npz": "application/octet-stream" for i in range(1, MAX_SAMPLES)}}
    main_file = "motion.npz"
    outputs = {"motion.npz": "core-motion", "motion_<i>.npz": "core-motion", "keys.json": "core-posekeys",
               "motion.bvh": "bvh", "kimodo.npz": "kimodo-npz"}
    request_model = KimodoRequest
    stages = ("encode", "sample", "export")
    cancel_grace_s = 15.0

    def __init__(self, settings: Any, app: Any, ks: KimodoSettings | None = None) -> None:
        self.ks = ks or KimodoSettings()
        super().__init__(settings, app, root=self.ks.path(settings.data_dir), keep_jobs=self.ks.keep_jobs,
                         max_queue=self.ks.max_queue, job_timeout_s=self.ks.job_timeout_s)
        self.mock = self.ks.use_mock(bool(getattr(settings, "mock", False)))
        self.worker: WorkerProcess | None = None
        self.worker_status: dict[str, Any] = {}
        self.model_state = "unloaded"  # unloaded | loading | loaded | error
        self.model_error: str | None = None
        self.load_step: str | None = None
        self.load_progress = 0.0
        self.load_started: float | None = None
        self.versions: dict[str, Any] = {}
        self.fps = FPS
        self.last_used = time.monotonic()
        self.unloaded_at: float | None = None
        self.loads = self.unloads = self.recycles = self.crashes = 0
        self._load_lock = asyncio.Lock()
        self._active: dict[str, JobContext] = {}
        self._recycling = False

    # -- lifecycle --------------------------------------------------------------

    async def start(self) -> None:
        await super().start()
        self.state = "starting"  # before any await: the runner must not take jobs yet
        try:
            await self._start_worker()
        except Exception as exc:
            self.state, self.error = "error", str(exc)
            raise
        self.state = "loading"
        self._spawn(self._initial_load())
        self._spawn(self._housekeeping())

    async def stop(self) -> None:
        await super().stop()
        await self._stop_worker()
        self.model_state = "unloaded"

    def _python(self) -> str:
        return sys.executable if self.mock else self.ks.python

    async def _start_worker(self) -> None:
        ks = self.ks
        python = self._python()
        if not self.mock and not Path(python).exists():
            raise FileNotFoundError(
                f"No Kimodo environment at {python}. Run setup-kimodo.cmd once (it makes .venv-kimodo and installs "
                "Kimodo), or point CHS_KIMODO_PYTHON at a Python that has Kimodo installed. CHS_KIMODO_MOCK=true "
                "tries the service without it.")
        args = ["--model", ks.model, "--text-encoder-device", ks.text_encoder_device, "--repo-dir", ks.repo_dir]
        if ks.deterministic:
            args.append("--deterministic")
        if self.mock:
            args += ["--mock", "--mock-delay", str(ks.mock_delay_s)]
        env: dict[str, str | None] = {
            "HF_HOME": getattr(self.settings, "hf_home", None), "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "TEXT_ENCODER_MODE": "local",
            "TEXT_ENCODER_DEVICE": ks.text_encoder_device}
        if ks.hf_token:
            env["HF_TOKEN"] = ks.hf_token
        self._recycling = False
        worker = WorkerProcess("kimodo", python=python, script=WORKER_SCRIPT, args=args, env=env,
                               on_event=self._on_event, on_exit=self._on_exit, start_timeout_s=ks.start_timeout_s)
        self.worker = worker
        try:
            await worker.start()
        except Exception:
            self.worker = None
            raise

    async def _stop_worker(self) -> None:
        worker, self.worker = self.worker, None
        if worker is not None:
            await worker.stop()
        self.worker_status = {}

    async def _initial_load(self) -> None:
        try:
            await self.ensure_loaded()
        except ChsError as exc:
            if exc.code in ("not_installed", "no_gpu"):  # a setup problem: say so, and refuse jobs
                self.state, self.error = "error", exc.message
                return
            # anything else (the GPU was busy, a download failed): the next job tries again
        except Exception as exc:  # noqa: BLE001
            self.log.exception("Kimodo failed to load")
            self.model_state, self.model_error = "error", f"{type(exc).__name__}: {exc}"
        if self.state in ("loading", "starting"):
            self.state = "ready"
            if self._wake is not None:
                self._wake.set()

    # -- the worker's events ------------------------------------------------------

    def _on_event(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "load":
            self.load_step = event.get("step")
            self.load_progress = float(event.get("progress") or 0)
            for ctx in self._active.values():
                if ctx.job.stage == "encode":
                    ctx.progress(ENCODE_SHARE * 0.8 * self.load_progress)
        elif kind == "progress":
            ctx = self._active.get(str(event.get("job_id")))
            if ctx is None:
                return
            stage = event.get("stage") or "sample"
            p = float(event.get("progress") or 0)
            if stage == "sample":
                if ctx.job.stage != "sample":
                    ctx.stage("sample", ENCODE_SHARE)
                ctx.progress(ENCODE_SHARE + (SAMPLE_END - ENCODE_SHARE) * p)
                ctx.job.stats["sample"] = f"{int(event.get('sample') or 0) + 1} of {event.get('samples') or 1}"
            else:
                ctx.progress(ENCODE_SHARE * (0.8 + 0.2 * p))
        elif kind == "recycling":
            self._recycling = True

    def _on_exit(self, code: int | None) -> None:
        worker = self.worker
        if worker is None or worker.stopping or self._closing:
            return  # stopped on purpose
        tail = worker.tail_text()
        self.worker, self.worker_status = None, {}
        self._spawn(worker.stop())  # it has gone already; this closes its HTTP client
        if code == RECYCLE_EXIT or self._recycling:
            # It left on purpose after a CUDA error (its GPU context can't be trusted). The next job starts a fresh one.
            self.recycles += 1
            self.model_state, self.model_error = "unloaded", None
            self.log.info("the Kimodo worker restarted itself after a GPU error; the next job loads the model again")
        else:
            self.crashes += 1
            self.model_state = "error"
            self.model_error = f"the Kimodo worker exited unexpectedly (code {code}){tail}"
            self.log.error("%s", self.model_error)
        self._recycling = False

    # -- the model ----------------------------------------------------------------

    async def ensure_loaded(self, ctx: JobContext | None = None) -> None:
        """Start the worker if it isn't running and load the model if it isn't loaded."""
        async with self._load_lock:
            if self.model_state == "loaded" and self.worker is not None and self.worker.alive:
                return
            if self.worker is None or not self.worker.alive:
                await self._stop_worker()
                await self._start_worker()
            self.model_state, self.model_error = "loading", None
            self.load_started, self.load_step, self.load_progress = time.time(), "waiting for the GPU", 0.0
            try:
                async with gpu.lease("kimodo (loading)", self.ks.need_gb, timeout_s=600):
                    self.load_step = "starting"
                    r = await self.worker.post("/load", {}, timeout=self.ks.load_timeout_s)  # type: ignore[union-attr]
            except gpu.GpuBusy as exc:
                self.model_state, self.model_error = "unloaded", exc.message
                raise
            except (httpx.HTTPError, OSError, RuntimeError) as exc:
                message = (f"lost the Kimodo worker while loading ({type(exc).__name__}: {exc})"
                           if not isinstance(exc, httpx.TimeoutException) else
                           f"Kimodo was still loading after {self.ks.load_timeout_s / 60:.0f} min (last step: {self.load_step}). "
                           "Raise CHS_KIMODO_LOAD_TIMEOUT_S if a first download is just slow.")
                self.model_state, self.model_error = "error", message
                await self._stop_worker()
                raise (WorkerFailed(message) if isinstance(exc, httpx.TimeoutException) else _recycled(message)) from None
            data = _json(r)
            if r.status_code != 200:
                err = data.get("error") or {}
                code = err.get("code") or "load_failed"
                self.model_state = "unloaded" if code in RECYCLING_CODES else "error"
                self.model_error = err.get("message") or f"the worker answered {r.status_code}"
                raise _worker_error(code, self.model_error)
            self.versions = data.get("versions") or {}
            self.fps = float(data.get("fps") or FPS)
            self.worker_status = data
            self.model_state, self.load_step = "loaded", None
            self.loads += 1
            self.last_used = time.monotonic()
            self.log.info("Kimodo is loaded (%s%s)", self.ks.model, ", mock" if self.mock else
                          f", text encoder on the {self.ks.text_encoder_device}")

    async def unload(self, reason: str = "asked to") -> None:
        """Stop the worker, handing back all its memory; the next job starts and loads it again."""
        async with self._load_lock:
            if self.worker is None and self.model_state != "loaded":
                return
            await self._stop_worker()
            self.model_state = "unloaded"
            self.unloads += 1
            self.unloaded_at = time.time()
            self.log.info("unloaded Kimodo (%s)", reason)

    async def _housekeeping(self) -> None:
        """Idle unload, and the worker's status (GPU memory) for the status page."""
        last_poll = 0.0
        while True:
            idle = self.ks.idle_unload_s
            await asyncio.sleep(min(2.0, max(0.05, idle / 4)) if idle > 0 else 2.0)
            if (idle > 0 and self.model_state == "loaded" and not self.running and not self.queue
                    and time.monotonic() - self.last_used >= idle and not self._load_lock.locked()):
                await self.unload(f"no job for {idle:.0f} s")
                continue
            w = self.worker
            if w is not None and w.alive and w.client is not None and time.monotonic() - last_poll > 2.0:
                last_poll = time.monotonic()
                try:
                    self.worker_status = await w.get("/status", timeout=3.0)
                except (httpx.HTTPError, OSError, ValueError, RuntimeError):
                    pass

    # -- jobs -------------------------------------------------------------------

    def validate(self, params: dict[str, Any]) -> dict[str, Any]:
        p = super().validate(params)
        timeline = build_timeline(p["prompts"], p.get("duration_s"))
        total = round(sum(s["duration"] for s in timeline), 4)
        if total > self.ks.max_duration_s:
            raise InputError(f"the prompts add up to {total:.1f} s; the limit is {self.ks.max_duration_s:.0f} s "
                             "(CHS_KIMODO_MAX_DURATION_S)")
        frames = sum(max(1, int(round(s["duration"] * FPS))) for s in timeline)
        constraints = p.get("constraints") or []
        for i, c in enumerate(constraints):
            kind = c.get("type")
            if kind is not None and kind not in CONSTRAINT_TYPES:
                raise InputError(f"constraints[{i}].type must be one of {', '.join(CONSTRAINT_TYPES)}, not {kind!r}")
            idx = c.get("frame_indices")
            if idx is not None:
                if not isinstance(idx, list) or not all(isinstance(f, int) and not isinstance(f, bool) for f in idx):
                    raise InputError(f"constraints[{i}].frame_indices must be a list of frame numbers")
                bad = [f for f in idx if not 0 <= f < frames]
                if bad:
                    raise InputError(f"constraints[{i}].frame_indices {bad[:5]} are outside the motion's {frames} frames")
        keys = p.get("extract_keys")
        if isinstance(keys, list):
            bad = [t for t in keys if not 0 <= t <= total]
            if bad:
                raise InputError(f"extract_keys {bad[:5]} are outside the motion's {total:.2f} s")
        p["timeline"] = timeline
        p["duration_s"] = total
        p["constraints"] = constraints or None
        p["seed"] = secrets.randbelow(2 ** 31) if p.get("seed") is None else int(p["seed"]) & 0x7FFFFFFF
        p["diffusion_steps"] = p.get("diffusion_steps") or self.ks.diffusion_steps
        p["post_processing"] = self.ks.post_processing if p.get("post_processing") is None else bool(p["post_processing"])
        return p

    async def on_cancel(self, job) -> None:
        w = self.worker
        if w is not None and w.alive and w.client is not None:
            try:
                await w.post("/cancel", timeout=5.0)
            except (httpx.HTTPError, OSError, RuntimeError):
                pass

    async def run(self, ctx: JobContext) -> None:
        job, p = ctx.job, ctx.params
        self._active[job.id] = ctx
        try:
            ctx.stage("encode", 0.0)
            t0 = time.perf_counter()
            if self.model_state != "loaded":
                ctx.job.stats["note"] = "loading Kimodo first"
            await self.ensure_loaded(ctx)
            job.timings["load_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            ctx.check_cancelled()
            ctx.progress(ENCODE_SHARE * 0.8)
            n = int(p["num_samples"])
            raw = [ctx.dir / f"raw_{i}.npz" for i in range(n)]
            skel_path = ctx.dir / "skeleton.json"
            body = {"job_id": job.id, "timeline": p["timeline"], "constraints": p.get("constraints"), "num_samples": n,
                    "seed": p["seed"], "outputs": [str(x) for x in raw], "skeleton_path": str(skel_path),
                    "diffusion_steps": p["diffusion_steps"], "post_processing": p["post_processing"],
                    "cfg_weight": p.get("cfg_weight"), "min_free_gb": 0 if self.mock else self.ks.need_gb}
            t1 = time.perf_counter()
            async with gpu.lease(f"kimodo job {job.id}", self._generate_gb(), timeout_s=600):
                w = self.worker
                if w is None or not w.alive:
                    raise _recycled(self.model_error or "the Kimodo worker stopped before the job could start; "
                                         "the next job starts a fresh one")
                try:
                    r = await w.post("/generate", body, timeout=self.job_timeout_s or None)
                except httpx.TimeoutException:
                    err = WorkerFailed(f"Kimodo didn't finish within {self.job_timeout_s:.0f} s (CHS_KIMODO_JOB_TIMEOUT_S)")
                    err.code, err.status_code = "timeout", 504
                    raise err from None
                except (httpx.HTTPError, OSError, RuntimeError) as exc:
                    if job.cancel_requested:
                        raise JobCancelled() from None
                    raise _recycled(f"lost the Kimodo worker during the job ({type(exc).__name__}: {exc}); the next "
                                         "job starts a fresh one" + w.tail_text()) from None
            data = _json(r)
            if r.status_code != 200:
                err = data.get("error") or {}
                if err.get("code") == "cancelled":
                    raise JobCancelled()
                raise _worker_error(err.get("code") or "generation_failed", err.get("message") or f"worker answered {r.status_code}")
            job.timings["generate_ms"] = round((time.perf_counter() - t1) * 1000, 1)
            job.stats["post_processing"] = bool(data.get("post_processing", p["post_processing"]))
            ctx.check_cancelled()
            ctx.stage("export", SAMPLE_END)
            t2 = time.perf_counter()
            await self._export(ctx, raw, skel_path)
            job.timings["export_ms"] = round((time.perf_counter() - t2) * 1000, 1)
        finally:
            self._active.pop(job.id, None)
            self.last_used = time.monotonic()

    def _generate_gb(self) -> float:
        # The model is already on the card, so the free-memory check is only for the activations.
        return 0.0 if self.mock else max(1.0, self.ks.need_gb / 4)

    async def _export(self, ctx: JobContext, raw: list[Path], skel_path: Path) -> None:
        job, p = ctx.job, ctx.params
        skeleton = json.loads(skel_path.read_text(encoding="utf-8"))
        fps = float(skeleton.get("fps") or self.fps)
        n = len(raw)
        uri = f"core://{self.service_id}/jobs/{job.id}/motion.npz"
        motions = []
        for i, path in enumerate(raw):
            name = "motion.npz" if i == 0 else f"motion_{i}.npz"
            meta = {"source": "kimodo", "model": self.ks.model, "mock": self.mock, "prompts": p["timeline"],
                    "seed": p["seed"], "sample": i, "job": job.id, "constraints": len(p.get("constraints") or []),
                    "uri": f"core://{self.service_id}/jobs/{job.id}/{name}"}
            motion = await asyncio.to_thread(self._convert, path, skeleton, fps, p["timeline"], meta)
            await asyncio.to_thread(save_motion, ctx.add_file(name), motion)
            motions.append(motion)
            ctx.progress(SAMPLE_END + (1 - SAMPLE_END) * 0.8 * (i + 1) / n)
        m0 = motions[0]
        keys = p.get("extract_keys")
        if keys is not None:
            pk = await asyncio.to_thread(extract_keys, m0, keys, max_keys=int(p.get("max_keys") or 8), motion_uri=uri,
                                    min_gap_s=float(p.get("keys_min_gap_s") or 1.0))
            await asyncio.to_thread(save_posekeys, ctx.add_file("keys.json"), pk)
            job.stats["keys"] = len(pk.keys)
        if p.get("bvh"):
            text = await asyncio.to_thread(motion_to_bvh, m0, scale=100.0)
            ctx.add_file("motion.bvh").write_text(text, encoding="utf-8")
        for i, path in enumerate(raw):
            if self.mock:
                path.unlink(missing_ok=True)
            else:  # Kimodo's own output, for its tools (kimodo_convert, the demo)
                os.replace(path, ctx.add_file("kimodo.npz" if i == 0 else f"kimodo_{i}.npz"))
        skel_path.unlink(missing_ok=True)
        job.stats.update({"frames": m0.num_frames, "fps": m0.fps, "duration_s": round(m0.duration_s, 3), "samples": n,
                          "prompts": len(p["timeline"]), "seed": p["seed"], "mock": self.mock,
                          "foot_contacts": m0.meta.get("foot_contacts"), "skeleton": "soma30"})
        job.stats.pop("note", None)
        job.stats.pop("sample", None)
        notes = []
        if self.mock and p.get("constraints"):
            notes.append("the mock generator ignores constraints")
        if p["post_processing"] and not job.stats.get("post_processing"):
            notes.append("generated without Kimodo's post-processing (MotionCorrection isn't installed in .venv-kimodo)")
        if notes:
            job.stats["note"] = "; ".join(notes)

    @staticmethod
    def _convert(path: Path, skeleton: dict[str, Any], fps: float, timeline: list[dict[str, Any]], meta: dict[str, Any]):
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        frames = int(np.asarray(data["posed_joints"]).shape[-3])
        return kimodo_to_motion(data, skeleton["joint_names"], skeleton["parents"], fps=fps,
                                neutral_joints=skeleton.get("neutral_joints"),
                                segments=segment_frames(timeline, frames, fps), meta=meta)

    # -- reporting --------------------------------------------------------------

    def gpu_bytes(self) -> int:
        mem = (self.worker_status or {}).get("memory") or {}
        return int(mem.get("reserved_bytes") or 0)

    def info(self) -> dict[str, Any]:
        out = super().info()
        st = self.worker_status or {}
        mem = st.get("memory") or {}
        w = self.worker
        ks = self.ks
        out.update({
            "mock": self.mock, "model": ks.model, "text_encoder_device": ks.text_encoder_device,
            "model_state": self.model_state, "model_error": self.model_error,
            "load_step": self.load_step if self.model_state == "loading" else None,
            "loading_for_s": round(time.time() - self.load_started, 1) if self.load_started and self.model_state == "loading" else None,
            "idle_unload_s": ks.idle_unload_s,
            "idle_for_s": round(time.monotonic() - self.last_used, 1) if not self.running else 0.0,
            "worker": {"pid": w.pid if w else None, "port": w.port if w else None, "alive": bool(w and w.alive),
                       "python": self._python(), "loads": self.loads, "unloads": self.unloads,
                       "fresh_starts_after_gpu_errors": self.recycles, "crashes": self.crashes,
                       "versions": self.versions or st.get("versions")},
            "memory": {"gpu": mem.get("gpu"), "gpu_total_gb": gpu.gb(mem.get("total_bytes")),
                       "gpu_free_gb": gpu.gb(mem.get("free_bytes")), "worker_reserved_gb": gpu.gb(mem.get("reserved_bytes")),
                       "worker_peak_gb": gpu.gb(mem.get("peak_bytes"))} if mem else {},
            "fps": self.fps,
            "defaults": {"duration_s": DEFAULT_DURATION_S, "diffusion_steps": ks.diffusion_steps,
                         "post_processing": ks.post_processing, "max_duration_s": ks.max_duration_s,
                         "max_samples": MAX_SAMPLES},
        })
        return out


def _json(r: httpx.Response) -> dict[str, Any]:
    try:
        data = r.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}
