"""Key poses, a locomotion timeline or primitives in, smooth SOMA motion out: NVIDIA's MotionBricks.

A job queue in CORE (``JobEngine``) and MotionBricks in a worker process (``worker.py`` in
``.venv-motionbricks``), like the mesh service. MotionBricks generates 24 to 64 frames at a time from
four context poses and one to four target poses, in about a millisecond on an RTX 4090, so a job is
"plan in CORE, chain generations in the worker, export in CORE":

1. **plan**: every pose source (library, a motion URI at a time, inline quaternions) is resolved here and
   placed (``plan``); a primitive expands into its key poses; a ``start`` motion's last four frames become
   the first context.
2. **generate**: one ``/generate`` call; the worker chains the generations (or steers the locomotion loop)
   and writes raw arrays.
3. **export**: ``motion.npz`` (core-motion, one segment per key, the runtime's own rest pose),
   ``motion.bvh`` (centimetres, as MotionBricks reads BVH), ``contacts.json``.

Live sessions (``live.py``) share the worker: one ``/live/step`` call per 30 Hz tick advances every open
session. The worker's model load takes a GPU lease (``gpu.lease``); generations don't, as they take
milliseconds.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import time
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from pydantic import BaseModel, Field

from ..config import ROOT
from ..errors import ChsError, InputError, NotReadyError, QueueFullError
from ..gpu import Timings
from ..jobs import JobCancelled, JobContext, JobEngine
from ..motion import formats
from ..workerkit import RECYCLE_EXIT
from ..workerproc import WorkerProcess
from . import plan as planner
from . import synth
from .library import PoseLibrary
from .settings import MotionBricksSettings

WORKER_SCRIPT = Path(__file__).resolve().parent / "worker.py"
MODES = {"keys": "keys", "locomotion": "locomotion", "timeline": "locomotion", "primitive": "primitive",
         "primitives": "primitive"}


class WorkerFailed(ChsError):
    status_code = 502
    code = "worker_failed"


def _worker_error(code: str, message: str) -> ChsError:
    if code == "cancelled":
        return JobCancelled(message)
    err = WorkerFailed(message)
    err.code = code
    err.status_code = {"not_ready": 503, "invalid_request": 400, "busy": 409, "out_of_memory": 507}.get(code, 502)
    return err


class MotionBricksRequest(BaseModel):
    mode: Literal["keys", "locomotion", "timeline", "primitive", "primitives"] = Field(
        "keys", description="keys: walk through key poses; locomotion (or timeline): follow speed and heading over "
                            "time; primitive(s): MotionBricks Smart Primitives or saved key lists, placed")
    keys: str | list[Any] | dict[str, Any] | None = Field(
        None, description="core-posekeys: a core:// / http(s) / data: URI or upload, or the keys themselves")
    start: str | None = Field(None, description="A core-motion URI to continue from (its last four frames)")
    timeline: list[dict[str, Any]] | None = Field(
        None, description="Locomotion: [{t, speed (m/s), heading_deg (0 = +Z, 90 = +X), style?}], linear between entries")
    duration_s: float | None = Field(None, gt=0, description="Locomotion length (default: the last entry's t + 2 s)")
    primitives: list[dict[str, Any]] | None = Field(
        None, description="Primitive mode: [{name, at: [x, z], facing_deg, variation?}] from the library")
    start_pose: str | dict[str, Any] | None = Field(
        None, description="Where locomotion or primitives start without a start motion (default: library idle)")
    start_at: list[float] | None = Field(None, min_length=2, max_length=2, description="[x, z] for start_pose")
    start_facing_deg: float | None = None
    segment_tokens: list[int] = Field([8, 14], min_length=2, max_length=2,
                                      description="Allowed generation lengths in tokens of 4 frames, within [6, 16]")
    precision: Literal["fp16", "fp32"] | None = Field(None, description="Default: CHS_MOTIONBRICKS_PRECISION")
    ik_pins: int | list[str] | str | None = Field(
        None, description="Pin hands/feet onto key poses with IK: left_hand, right_hand, left_foot, right_foot, hands, feet, all")
    style: str | None = Field(None, description="Locomotion style (picks gait clips from the library)")
    seed: int | None = Field(None, description="Accepted for pipelines; MotionBricks is deterministic")


class MotionBricksEngine(JobEngine):
    service_id = "motionbricks"
    files = {"motion.npz": "application/octet-stream", "motion.bvh": "text/plain; charset=utf-8",
             "contacts.json": "application/json", "plan.json": "application/json"}
    main_file = "motion.npz"
    file_inputs = {"keys": "core-posekeys key poses (keys mode)", "start": "core-motion to continue from (its last 4 frames)"}
    optional_inputs = frozenset({"keys", "start"})
    outputs = {"motion.npz": "core-motion", "motion.bvh": "bvh", "contacts.json": "json", "plan.json": "json"}
    request_model = MotionBricksRequest
    stages = ("plan", "generate", "export")
    max_input_bytes = 256 * 1024 * 1024

    def __init__(self, settings: Any, app: Any, mb: MotionBricksSettings) -> None:
        super().__init__(settings, app, root=mb.jobs_path(settings.data_dir), keep_jobs=mb.keep_jobs,
                         max_queue=mb.max_queue, job_timeout_s=mb.job_timeout_s, concurrency=1)
        self.mb = mb
        self.mock = mb.use_mock(bool(getattr(settings, "mock", False)))
        self.library = PoseLibrary(mb.library_path(settings.data_dir), repo_dir=Path(mb.repo_dir),
                                   allow_samples=mb.allow_samples)
        self.worker: WorkerProcess | None = None
        self.worker_status: dict[str, Any] = {}
        self.load_step: str | None = None
        self.load_started: float | None = None
        self.restarts = 0
        self.recycles = 0
        self.worker_generation = 0  # bumped on every (re)start: live sessions reopen on the new worker
        self._recycling = False
        self._was_ready = False
        self._tasks: list[asyncio.Task] = []
        self._loaded = asyncio.Event()
        # live sessions
        self.sessions: dict[str, Any] = {}
        self._ticker: asyncio.Task | None = None
        self.live_timings = Timings(maxlen=256)
        self.rest_runtime: tuple[np.ndarray, np.ndarray] | None = None
        self.unloaded = False  # stopped after CHS_MOTIONBRICKS_IDLE_UNLOAD_S idle; the next job or session starts it
        self.unloads = 0
        self.last_used = time.monotonic()
        self._wake_lock = asyncio.Lock()

    # -- lifecycle ----------------------------------------------------------------

    def python(self) -> str:
        return sys.executable if self.mock else self.mb.python

    def worker_args(self) -> list[str]:
        mb = self.mb
        args = ["--repo-dir", mb.repo_dir, "--precision", mb.precision, "--trt-cache", mb.trt_cache, "--device", mb.device]
        if self.mock:
            args += ["--mock", "--mock-delay", str(mb.mock_delay_s)]
        return args

    async def start(self) -> None:
        await super().start()
        mb = self.mb
        if not self.mock:
            if not Path(mb.python).exists():
                raise FileNotFoundError(
                    f"No MotionBricks environment at {mb.python}. Run setup-motionbricks.cmd once (it clones "
                    "NVlabs/motionbricks and makes .venv-motionbricks), or point CHS_MOTIONBRICKS_PYTHON at a Python "
                    "with MotionBricks installed. CHS_MOTIONBRICKS_MOCK=true tries the service without it.")
            if not (Path(mb.repo_dir) / "motionbricks").is_dir():
                raise FileNotFoundError(f"No MotionBricks checkout at {mb.repo_dir}. Run setup-motionbricks.cmd, or set "
                                        "CHS_MOTIONBRICKS_REPO_DIR.")
        await asyncio.to_thread(self.library.scan)
        self.state = "starting"
        self._tasks = [asyncio.create_task(self._boot(), name="motionbricks-boot"),
                       asyncio.create_task(self._poll(), name="motionbricks-poller")]
        if self.mock:  # quick: let tests and the UI find it ready
            try:
                await asyncio.wait_for(asyncio.shield(self._loaded.wait()), self.mb.start_timeout_s)
            except asyncio.TimeoutError:
                pass
            if self.state == "error":
                raise RuntimeError(self.error or "the MotionBricks worker failed")

    async def _boot(self, delay: float = 0.0) -> None:
        if delay:
            await asyncio.sleep(delay)
        if self._closing:
            return
        self._loaded.clear()
        self.state, self.error = "starting", None
        self.load_started, self.load_step = time.time(), "starting the worker"
        try:
            if self.mock:
                await self._start_worker()
                await self._wait_loaded()
            else:
                from ..gpu import lease

                self.load_step = "waiting for the GPU"
                async with lease("motionbricks: loading the model", self.mb.min_free_gb,
                                 timeout_s=self.mb.load_timeout_s):
                    await self._start_worker()
                    await self._wait_loaded()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self.state, self.error = "error", self.error or f"{type(exc).__name__}: {exc}"
            self.log.error("MotionBricks didn't start: %s", self.error)
        finally:
            self._loaded.set()

    async def _start_worker(self) -> None:
        if self.worker is not None:
            await self.worker.stop()
        self.worker = WorkerProcess("motionbricks", python=self.python(), script=WORKER_SCRIPT, args=self.worker_args(),
                                    env={"PYTHONUTF8": "1"}, on_event=self._on_event, on_exit=self._on_exit,
                                    start_timeout_s=self.mb.start_timeout_s,
                                    cwd=Path(self.mb.repo_dir) if not self.mock and Path(self.mb.repo_dir).is_dir() else ROOT)
        await self.worker.start()
        self.worker_generation += 1
        if self.state == "starting":
            self.state = "loading"

    async def _wait_loaded(self) -> None:
        deadline = time.monotonic() + self.mb.load_timeout_s
        while self.state in ("starting", "loading"):
            if time.monotonic() > deadline:
                minutes = self.mb.load_timeout_s / 60
                self.error = (f"MotionBricks was still loading after {minutes:.0f} min (last step: {self.load_step}). "
                              "Its lines in this service's Logs tab show where it stopped; raise "
                              "CHS_MOTIONBRICKS_LOAD_TIMEOUT_S if the first TensorRT build is just slow.")
                if self.worker is not None:
                    self.worker.stopping = True
                    await self.worker.stop()
                self.state = "error"
                return
            await asyncio.sleep(0.1)

    async def stop(self) -> None:
        self._closing = True
        for s in list(self.sessions.values()):
            s.closed = True
        self.sessions.clear()
        tasks = [*self._tasks] + ([self._ticker] if self._ticker else [])
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._tasks, self._ticker = [], None
        if self.worker is not None:
            await self.worker.stop()
            self.worker = None
        await super().stop()

    def _on_event(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if event.get("versions"):
            self.worker_status = {**self.worker_status, "versions": event["versions"]}
        if kind == "step":
            self.load_step = event.get("step")
        elif kind == "recycling":
            self._recycling = True
            self.log.info("the MotionBricks worker is restarting: %s", event.get("reason"))
        elif kind == "state":
            state = event.get("state")
            if state == "ready":
                self.state, self.error = "ready", None
                self._was_ready = True
                self.log.info("MotionBricks is ready%s", " (mock)" if self.mock else "")
                if self._wake is not None:
                    self._wake.set()
            elif state == "error":
                self.state, self.error = "error", event.get("error")
                self.log.error("MotionBricks failed to load: %s", self.error)
            elif state == "loading" and self.state != "ready":
                self.state = "loading"

    def _on_exit(self, code: int | None) -> None:
        w = self.worker
        if self._closing or (w is not None and w.stopping):
            return
        if code == RECYCLE_EXIT or self._recycling:
            # It left on purpose after a CUDA error (its GPU context can't be trusted): not a crash.
            self._recycling = False
            self.recycles += 1
            self.state, self.error = "loading", None
            self.log.info("starting a fresh MotionBricks worker")
            self._tasks.append(asyncio.create_task(self._boot(delay=0.2), name="motionbricks-restart"))
            return
        tail = w.tail_text() if w else ""
        message = f"the MotionBricks worker exited unexpectedly (code {code}){tail}"
        if self._was_ready and self.restarts < 3:
            # It worked before, so this is a crash rather than a setup problem: start it again. Queued jobs wait
            # (state "loading") instead of failing; the running one fails with worker_recycled (``call``).
            self.restarts += 1
            self.state, self.error = "loading", None
            self.load_step = f"restarting after a crash ({self.restarts} of 3)"
            self.log.warning("%s; restarting it (restart %d of 3)", message, self.restarts)
            self._tasks.append(asyncio.create_task(self._boot(delay=1.0), name="motionbricks-restart"))
            return
        self.state, self.error = "error", message

    def touch(self) -> None:
        self.last_used = time.monotonic()

    def idle_for(self) -> float:
        return time.monotonic() - self.last_used

    async def unload(self, reason: str = "asked to") -> None:
        """Stop the worker (TensorRT hands back its GPU memory, so other services' leases can have it). The engine
        stays ``ready``: the next job or live session starts the worker again (``ensure_worker``)."""
        async with self._wake_lock:
            if self.unloaded or self.worker is None or self.sessions or self.running or self.queue:
                return
            w, self.worker = self.worker, None
            self.unloaded = True
            await w.stop()
            self.worker_status = {}
            self.unloads += 1
            self.log.info("stopped the MotionBricks worker (%s); the next job starts it again", reason)

    async def ensure_worker(self) -> None:
        """Start the worker again after an idle unload, and wait until it's ready."""
        self.touch()
        if not self.unloaded:
            return
        async with self._wake_lock:
            if not self.unloaded:
                return
            self.unloaded = False
            ready = self.state == "ready"
            await self._boot()
            if self.state != "ready":
                raise NotReadyError(self.error or f"MotionBricks didn't start again ({self.state})")
            if ready and self._wake is not None:
                self._wake.set()

    async def _poll(self) -> None:
        while True:
            await asyncio.sleep(1.5 if self.state == "ready" else 0.5)
            idle = self.mb.idle_unload_s
            if (idle > 0 and self.state == "ready" and not self.unloaded and not self.sessions and not self.running
                    and not self.queue and self.idle_for() >= idle and not self._wake_lock.locked()):
                await self.unload(f"no job or live session for {idle:.0f} s")
                continue
            w = self.worker
            if w is None or not w.alive or w.client is None:
                continue
            try:
                status = await w.get("/status", timeout=5.0)
            except (httpx.HTTPError, OSError, ValueError):
                continue
            self.worker_status = status
            if status.get("load_step") and self.state in ("starting", "loading"):
                self.load_step = status["load_step"]
            if status.get("state") in ("ready", "error") and self.state in ("starting", "loading"):
                self._on_event({"event": "state", "state": status["state"], "error": status.get("error")})

    def _restarting(self) -> bool:
        return any(t.get_name() == "motionbricks-restart" and not t.done() for t in self._tasks)

    # -- worker calls -------------------------------------------------------------

    def _recycled_error(self, message: str) -> ChsError:
        """A job lost to a worker restart: code ``worker_recycled``, which the Flows runner retries once."""
        text = message + " The worker is restarting; try again in a moment."
        try:
            from ..jobs import WorkerRecycled  # the shared error, once jobs.py has it
        except ImportError:
            WorkerRecycled = None  # noqa: N806
        if WorkerRecycled is not None:
            try:
                return WorkerRecycled(text)
            except TypeError:
                pass
        err = WorkerFailed(text)
        err.code, err.status_code = "worker_recycled", 503
        return err

    def _worker_going(self) -> bool:
        w = self.worker
        return (self._recycling or self._restarting() or self.state in ("starting", "loading")
                or (w is not None and w.returncode == RECYCLE_EXIT) or self.unloaded)

    async def call(self, path: str, body: dict[str, Any], timeout: float | None = 30.0) -> dict[str, Any]:
        w = self.worker
        if w is None or not w.alive or w.client is None:
            if self._worker_going():
                raise self._recycled_error(f"the MotionBricks worker is restarting ({self.state}).")
            raise NotReadyError(self.error or f"the MotionBricks worker isn't running ({self.state})")
        try:
            r = await w.post(path, body, timeout=timeout)
        except (httpx.HTTPError, OSError) as exc:
            # Did it leave to be recycled, or crash and get restarted? Give its exit a moment to arrive.
            for _ in range(20):
                if not w.alive and (w.returncode is not None):
                    break
                await asyncio.sleep(0.05)
            if self._worker_going() or (not w.alive and self._was_ready and self.restarts < 3):
                raise self._recycled_error(f"lost the MotionBricks worker during {path} "
                                           f"({type(exc).__name__}, exit code {w.returncode}).") from None
            raise WorkerFailed(f"lost the MotionBricks worker ({type(exc).__name__}: {exc}){w.tail_text()}") from None
        try:
            data = r.json()
        except ValueError:
            raise WorkerFailed(f"the MotionBricks worker answered {r.status_code} without JSON") from None
        if r.status_code != 200:
            err = data.get("error") or {}
            code = err.get("code") or "worker_failed"
            message = err.get("message") or f"worker answered {r.status_code}"
            if code == "cuda_error":  # the worker recycles itself after answering
                raise self._recycled_error(message)
            raise _worker_error(code, message)
        return data

    async def on_cancel(self, job) -> None:
        if self.worker is not None and self.worker.alive:
            try:
                await self.worker.post("/cancel", timeout=3.0)
            except (httpx.HTTPError, OSError):
                pass

    async def ensure_precision(self, precision: str) -> None:
        if precision == self.worker_status.get("precision", self.mb.precision) or self.mock and precision == self.mb.precision:
            return
        if self.sessions:
            raise InputError(f"the worker runs {self.worker_status.get('precision')}; close the live sessions to switch "
                             f"to {precision}")
        if self.mock:
            await self.call("/load", {"precision": precision}, timeout=60)
        else:
            from ..gpu import lease

            async with lease("motionbricks: switching precision", self.mb.min_free_gb, timeout_s=self.mb.load_timeout_s):
                await self.call("/load", {"precision": precision}, timeout=self.mb.load_timeout_s)
        self.worker_status["precision"] = precision

    # -- jobs ---------------------------------------------------------------------

    def validate(self, params: dict[str, Any]) -> dict[str, Any]:
        p = super().validate(params)
        p["mode"] = MODES[p["mode"]]
        lo, hi = p["segment_tokens"]
        try:
            synth.token_range(min(lo, hi), max(lo, hi))
        except ValueError as exc:
            raise InputError(str(exc)) from None
        if not (synth.MIN_TOKENS <= lo <= synth.MAX_TOKENS and synth.MIN_TOKENS <= hi <= synth.MAX_TOKENS):
            raise InputError(f"segment_tokens must lie within [{synth.MIN_TOKENS}, {synth.MAX_TOKENS}]")
        planner.ik_mask(p.get("ik_pins"))
        if p["mode"] == "locomotion" and not p.get("timeline"):
            raise InputError("locomotion mode needs a timeline: [{t, speed, heading_deg}]")
        if p["mode"] == "primitive" and not p.get("primitives"):
            raise InputError("primitive mode needs primitives: [{name, at, facing_deg}]")
        if isinstance(p.get("keys"), (list, dict)):
            if isinstance(p["keys"], list) and len(p["keys"]) > self.mb.max_keys or \
                    isinstance(p["keys"], dict) and len(p["keys"].get("keys") or []) > self.mb.max_keys:
                raise InputError(f"at most {self.mb.max_keys} keys")
            planner.keys_from_input(None, p["keys"])  # fail at submit, not in the job
        if p.get("duration_s") and p["duration_s"] > self.mb.max_duration_s:
            raise InputError(f"duration_s is at most {self.mb.max_duration_s:.0f}")
        return p

    async def accept(self, job) -> None:
        if job.params.get("mode") == "keys" and "keys" not in job.inputs and not isinstance(job.params.get("keys"), (list, dict)):
            raise InputError("keys mode needs keys: a core-posekeys URI or upload, or the keys themselves")
        if job.params.get("mode") == "keys" and "keys" in job.inputs:
            keys = planner.keys_from_input(self.job_dir(job) / job.inputs["keys"], None)
            if len(keys) > self.mb.max_keys:
                raise InputError(f"at most {self.mb.max_keys} keys")

    async def _start_window(self, ctx: JobContext, res: planner.Resolver,
                            p: dict[str, Any]) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
        """The context: the last 4 frames of ``start``, else ``start_pose`` placed (or None for keys mode)."""
        if ctx.has_input("start"):
            try:
                m = formats.load_motion(ctx.input("start"))
            except formats.FormatError as exc:
                raise InputError(f"start: {exc}") from None
            frames = planner.motion_frames(m)
            if (m.meta or {}).get("evaluation_only"):
                res.evaluation_only = True
            w = {"local_rot": frames["local_rot"][-4:], "root_pos": frames["root_pos"][-4:]}
            if w["root_pos"].shape[0] < 4:
                pad = 4 - w["root_pos"].shape[0]
                w = {k: np.concatenate([np.repeat(v[:1], pad, 0), v]) for k, v in w.items()}
            return w, {"continues": p.get("start")}
        if p["mode"] == "keys":
            return None, {}
        at = p.get("start_at")
        if at is None and p["mode"] == "primitive":
            first = (p.get("primitives") or [{}])[0]
            at = first.get("at") or [0.0, 0.0]
        window, _ = await res.placed({"pose": p.get("start_pose") or {"library": "idle"}, "at": at or [0.0, 0.0],
                                      "facing_deg": p.get("start_facing_deg") or 0.0}, "start_pose")
        still = synth.still_window(window["local_rot"][0], window["root_pos"][0])
        return still, {}

    async def build_plan(self, ctx: JobContext) -> dict[str, Any]:
        p = ctx.params
        res = planner.Resolver(self.app, self.library, ctx.dir / "in", self.max_input_bytes)
        lo, hi = sorted(p["segment_tokens"])
        tokens = synth.token_range(lo, hi)
        ik = planner.ik_mask(p.get("ik_pins"))
        context, extra = await self._start_window(ctx, res, p)
        body: dict[str, Any] = {"job_id": ctx.job.id, "joint_names": list(formats.SOMA30_JOINTS),
                                "parents": list(formats.SOMA30_PARENTS), "tokens": list(tokens)}
        summary: dict[str, Any] = {"mode": p["mode"], "segment_tokens": [lo, hi], **extra}
        if p["mode"] in ("keys", "primitive"):
            if p["mode"] == "keys":
                keys = planner.keys_from_input(ctx.input("keys") if ctx.has_input("keys") else None,
                                               None if ctx.has_input("keys") else p.get("keys"))
                targets = await planner.plan_keys(res, keys, tokens=tokens, ik=ik, context=context)
            else:
                targets = await planner.plan_primitives(res, p["primitives"], tokens=tokens, ik=ik)
            body.update(mode="keys", context=planner.jsonable(context) if context is not None else None,
                        targets=[{**{k: v for k, v in t.items() if k not in ("window", "source", "t", "late_frames")},
                                  "window": planner.jsonable(t["window"])} for t in targets])
            summary["keys"] = [{"source": t.get("source"), "at": [round(float(t["window"]["root_pos"][0][0]), 4),
                                                                   round(float(t["window"]["root_pos"][0][2]), 4)],
                                "facing_deg": round(float(synth.yaw_of(t["window"]["local_rot"][0, 0])), 3),
                                "tokens": t["tokens"], "wait_frames": t["wait_frames"], "hold_frames": t["hold_frames"],
                                "t": t.get("t"),
                                "late_s": None if t.get("late_frames") is None else round(t["late_frames"] / synth.FPS, 3)}
                               for t in targets]
            late = [k["late_s"] for k in summary["keys"] if k["late_s"]]
            summary["late_s"] = round(max(late), 3) if late else 0.0
            if late:
                ctx.log.info("%d key(s) come less than 24 frames (MotionBricks' shortest move) after the one before: "
                             "they land up to %.2f s late", len(late), max(late))
        else:
            assert context is not None
            timeline = planner.normalise_timeline(p["timeline"], float(synth.yaw_of(context["local_rot"][-1, 0])))
            if p.get("style"):
                for e in timeline:
                    e["style"] = e.get("style") or p["style"]
            duration = float(p.get("duration_s") or (timeline[-1]["t"] + 2.0))
            idle, _ = res.library.window("idle")
            loco: dict[str, Any] = {"start": planner.jsonable(context), "timeline": timeline, "duration_s": duration,
                                    "idle": planner.jsonable(idle), "base_pose": np.round(idle["local_rot"][0], 6).tolist()}
            if not self.mock:
                gaits = planner.gait_windows(self.library, {e.get("style") for e in timeline})
                if any(g.get("evaluation_only") for g in gaits.values()):
                    res.evaluation_only = True
                loco["gaits"] = {k: {"window": g["window"], "speed_mps": g["speed_mps"]} for k, g in gaits.items()}
                summary["gaits"] = list(gaits)
                if not gaits:
                    ctx.log.warning("no gait clips in the library: MotionBricks steers towards the idle pose, which looks "
                                    "like gliding. Add walk/jog BVH clips (or CHS_MOTIONBRICKS_ALLOW_SAMPLES=true).")
            body.update(mode="locomotion", locomotion=loco)
            summary.update(timeline=timeline, duration_s=duration)
        summary["evaluation_only"] = res.evaluation_only
        summary["sources"] = res.sources
        summary["fallbacks"] = res.fallbacks
        return {"body": body, "summary": summary}

    async def run(self, ctx: JobContext) -> None:
        try:
            await self._run(ctx)
        finally:
            self.touch()

    async def _run(self, ctx: JobContext) -> None:
        p = ctx.params
        t0 = time.perf_counter()
        ctx.stage("plan", 0.0)
        planned = await self.build_plan(ctx)
        summary = planned["summary"]
        (ctx.add_file("plan.json")).write_text(json.dumps(summary, indent=1), encoding="utf-8")
        ctx.job.timings["plan_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        ctx.check_cancelled()

        ctx.stage("generate", 0.2)
        if self.unloaded:
            ctx.job.stats["note"] = "starting MotionBricks again (it was unloaded while idle)"
            t_load = time.perf_counter()
            await self.ensure_worker()
            ctx.job.timings["load_ms"] = round((time.perf_counter() - t_load) * 1000, 1)
            ctx.job.stats.pop("note", None)
        precision = p.get("precision") or self.mb.precision
        await self.ensure_precision(precision)
        raw = ctx.dir / "raw.npz"
        body = {**planned["body"], "out_path": str(raw)}
        t1 = time.perf_counter()
        result = await self.call("/generate", body, timeout=self.mb.job_timeout_s)
        ctx.job.timings["generate_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        for k, v in (result.get("timings") or {}).items():
            if k.endswith("_ms"):
                ctx.job.timings[f"worker_{k}" if not k.startswith("worker") else k] = v
        ctx.check_cancelled()

        ctx.stage("export", 0.85)
        t2 = time.perf_counter()
        motion = await asyncio.to_thread(self._export, ctx, raw, summary, precision, result)
        ctx.job.timings["export_ms"] = round((time.perf_counter() - t2) * 1000, 1)
        ctx.job.stats = {"frames": motion.num_frames, "duration_s": round(motion.duration_s, 3),
                         "segments": int(len(motion.segments)), "fps": motion.fps, "mode": p["mode"],
                         "evaluation_only": bool(summary.get("evaluation_only")), "mock": self.mock,
                         "generations": (result.get("timings") or {}).get("generations"),
                         "late_s": summary.get("late_s", 0.0), "inline_fallbacks": len(summary.get("fallbacks") or [])}
        self.restarts = 0  # a job went through: the worker is healthy again
        try:
            raw.unlink()
        except OSError:
            pass

    def _export(self, ctx: JobContext, raw: Path, summary: dict[str, Any], precision: str,
                result: dict[str, Any]) -> formats.Motion:
        with np.load(raw) as z:
            data = {k: z[k] for k in z.files}
        if "rest_local_pos" in data:
            rest_pos, rest_rot = data["rest_local_pos"], data["rest_local_rot"]
            self.rest_runtime = (rest_pos, rest_rot)
        else:
            rest_pos, rest_rot = formats.default_soma_rest()
        meta = {"source": "motionbricks", "generator": "mock" if self.mock else "MotionBricks SOMA N1",
                "mode": summary["mode"], "precision": precision, "segment_tokens": summary.get("segment_tokens"),
                "key_frames": [int(x) for x in data.get("hits", np.zeros(0)).tolist()],
                "evaluation_only": bool(summary.get("evaluation_only"))}
        if summary.get("continues"):
            meta["continues"] = summary["continues"]
        rot = synth.qnorm(data["local_rot"].astype(np.float64)).astype(np.float32)
        m = formats.Motion(fps=float(synth.FPS), joint_names=list(formats.SOMA30_JOINTS), parents=np.array(formats.SOMA30_PARENTS),
                           rest_local_pos=rest_pos, rest_local_rot=rest_rot, local_rot=rot, root_pos=data["root_pos"],
                           foot_contacts=data["foot_contacts"], segments=data["segments"], meta=meta)
        formats.validate_motion(m)
        formats.save_motion(ctx.add_file("motion.npz"), m)
        ctx.add_file("motion.bvh").write_text(formats.motion_to_bvh(m, scale=100.0), encoding="utf-8")
        contacts = {"fps": m.fps, "joints": list(formats.CONTACT_JOINTS), "frames": m.num_frames,
                    "segments": m.segments.tolist(), "key_frames": meta["key_frames"],
                    "contacts": np.round(m.foot_contacts.astype(np.float64), 3).tolist()}
        ctx.add_file("contacts.json").write_text(json.dumps(contacts), encoding="utf-8")
        return m

    # -- live sessions ------------------------------------------------------------

    def register(self, session: Any) -> None:
        if len(self.sessions) >= self.mb.max_live_sessions:
            raise QueueFullError(f"{len(self.sessions)} live MotionBricks sessions are open; the limit is "
                                 f"{self.mb.max_live_sessions} (CHS_MOTIONBRICKS_MAX_LIVE_SESSIONS)")
        self.sessions[session.id] = session
        if self._ticker is None or self._ticker.done():
            self._ticker = asyncio.create_task(self._tick(), name="motionbricks-live")

    def unregister(self, session: Any) -> None:
        self.sessions.pop(session.id, None)

    async def _tick(self) -> None:
        """30 Hz for every open session, in one worker call per tick (frames that fell behind are caught up,
        up to 4 per tick)."""
        period = 1.0 / synth.FPS
        next_at = time.monotonic()
        while self.sessions:
            now = time.monotonic()
            due = max(1, min(4, int((now - next_at) / period) + 1))
            next_at += due * period
            if next_at < now - 1.0:  # far behind (a long pause): don't try to catch up
                next_at = now + period
            ready = [s for s in self.sessions.values() if s.worker_generation == self.worker_generation and s.opened_on_worker]
            for s in self.sessions.values():
                if s.worker_generation != self.worker_generation and self.state == "ready" and not s.reopening:
                    self._spawn(s.reopen())
            if ready and self.state == "ready":
                t0 = time.perf_counter()
                try:
                    data = await self.call("/live/step", {"sessions": [s.id for s in ready], "frames": due}, timeout=5.0)
                except ChsError as exc:
                    for s in ready:
                        s.push_error(exc)
                    await asyncio.sleep(0.5)
                    continue
                self.live_timings.add(step_ms=(time.perf_counter() - t0) * 1000)
                self.touch()
                for s in ready:
                    blob = (data.get("frames") or {}).get(s.id)
                    if blob is not None:
                        s.push(base64.b64decode(blob))
                for sid in data.get("missing") or []:
                    s = self.sessions.get(str(sid))
                    if s is not None:
                        s.opened_on_worker = False
                        self._spawn(s.reopen())
            delay = next_at - time.monotonic()
            await asyncio.sleep(max(0.0, delay))

    # -- reporting ----------------------------------------------------------------

    def info(self) -> dict[str, Any]:
        out = super().info()
        st = self.worker_status or {}
        w = self.worker
        out.update({
            "mock": self.mock, "precision": st.get("precision") or self.mb.precision,
            "load_step": self.load_step if self.state in ("starting", "loading") else None,
            "loading_for_s": round(time.time() - self.load_started, 1)
            if self.load_started and self.state in ("starting", "loading") else None,
            "worker": {"pid": w.pid if w else None, "port": w.port if w else None, "alive": bool(w and w.alive),
                       "python": self.python(), "restarts": self.restarts, "fresh_starts_after_gpu_errors": self.recycles,
                       "versions": st.get("versions"), "uptime_s": st.get("uptime_s"), "jobs_done": st.get("jobs_done")},
            "live": {"sessions": len(self.sessions), "max": self.mb.max_live_sessions,
                     "timings": self.live_timings.snapshot()},
            "library": {"dir": str(self.library.dir), "entries": len(self.library.entries),
                        "allow_samples": self.mb.allow_samples},
            "repo_dir": self.mb.repo_dir, "trt_cache": self.mb.trt_cache,
            "unloaded": self.unloaded, "unloads": self.unloads, "idle_unload_s": self.mb.idle_unload_s,
            "idle_for_s": round(self.idle_for(), 1) if not self.running and not self.sessions else 0.0,
        })
        return out
