"""GLB in, rigged GLB out: a job queue in CORE, Puppeteer in WSL2.

How a job runs
--------------
1. **prepare**: the GLB is read, every mesh placed in world space, and welded into one
   geometry-only mesh (``mesh/model.obj``) for Puppeteer. Welding is deterministic, so every
   vertex of the original file knows which welded vertex it became.
2. **skeleton**: Puppeteer's recommended setup (joint tokens, diverse-pose checkpoint) predicts a
   joint tree (``skeleton/joint_diverse/model_pred.txt``).
3. **skinning**: Puppeteer predicts skin weights for that skeleton. If its output can't be matched
   to the mesh, or the step fails, weights fall back to inverse distance to the nearest bones and
   the job says so (``stats.skin_note``). The rig is still usable.
4. **export**: the *uploaded* GLB gets the skin: joints, ``JOINTS_0`` / ``WEIGHTS_0`` and one skin,
   with every material, texture and image untouched (``rigged.glb``). Next to it go ``rig.json``
   (joint tree with the GLB's bone names, limb labels, IK chains with pole targets) and
   ``rig.txt`` (Puppeteer's own text format, with skin lines). ``rig.json`` is also inside the GLB,
   as the ``Rig`` node's extras (three.js: ``scene.getObjectByName("Rig").userData.core_rig``).

One job runs at a time; Puppeteer steps are separate processes, so nothing stays on the GPU
between jobs. Every job keeps its files in ``<data_dir>/rig/<job id>/`` and survives restarts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import shutil
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Settings
from ..errors import ChsError, InputError, NotReadyError, QueueFullError, TooLargeError
from ..gpu import Timings
from . import glb as glbmod
from . import rigdata
from .puppeteer import APPROACH, MESH_NAME, PuppeteerRunner, StepCancelled, StepFailed

log = logging.getLogger("chs_server.rig")

STAGES = (("prepare", 0.05), ("skeleton", 0.45), ("skinning", 0.40), ("export", 0.10))
STAGE_START = {name: sum(share for _, share in STAGES[:i]) for i, (name, _) in enumerate(STAGES)}
STAGE_SHARE = dict(STAGES)
EXPECTED_S = {"skeleton": 60.0, "skinning": 90.0}  # until real timings exist, for the progress bar only
TEXT = "text/plain; charset=utf-8"
FILES = {"rigged.glb": "model/gltf-binary", "rig.json": "application/json", "rig.txt": TEXT, "input.glb": "model/gltf-binary",
         "skeleton.log": TEXT, "skinning.log": TEXT}


class JobNotFound(ChsError):
    status_code = 404
    code = "job_not_found"


class JobConflict(ChsError):
    status_code = 409
    code = "job_conflict"


class GpuBusy(ChsError):
    status_code = 503
    code = "gpu_busy"


class Cancelled(ChsError):
    status_code = 409
    code = "cancelled"


@dataclass
class RigJob:
    id: str
    created: float
    name: str  # the uploaded file's name
    source: str  # upload | mesh
    mesh_job: str | None
    params: dict[str, Any]
    status: str = "queued"  # queued | running | done | failed | cancelled
    stage: str | None = None
    progress: float = 0.0
    error: dict[str, Any] | None = None
    started: float | None = None
    finished: float | None = None
    timings: dict[str, float] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)
    cancel_requested: bool = False
    done: asyncio.Event | None = field(default=None, repr=False, compare=False)

    SAVED = ("id", "created", "name", "source", "mesh_job", "params", "status", "stage", "progress", "error", "started",
             "finished", "timings", "stats", "files")

    @property
    def finished_state(self) -> bool:
        return self.status in ("done", "failed", "cancelled")

    def to_json(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.SAVED}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RigJob":
        return cls(**{k: data[k] for k in cls.SAVED if k in data})

    def public(self, queue_position: int | None = None) -> dict[str, Any]:
        out = self.to_json()
        base = f"/v1/rig/jobs/{self.id}"
        out["urls"] = {name: f"{base}/{name}" for name in self.files}
        out["queue_position"] = queue_position
        if self.started:
            out["elapsed_s"] = round((self.finished or time.time()) - self.started, 1)
        return out


class RigEngine:
    def __init__(self, settings: Settings, app: Any = None) -> None:
        self.settings = settings
        self.app = app
        self.state = "stopped"  # checking | ready | error | stopped
        self.error: str | None = None
        self.mock = settings.rig_use_mock
        self.runner = PuppeteerRunner(settings)
        self.root = settings.rig_path
        self.jobs: OrderedDict[str, RigJob] = OrderedDict()
        self.queue: deque[str] = deque()
        self.running: RigJob | None = None
        self.timings = Timings(maxlen=128)
        self.jobs_total = 0
        self.checked_at: float | None = None
        self._wake: asyncio.Event | None = None
        self._tasks: list[asyncio.Task] = []

    # -- lifecycle --------------------------------------------------------------

    async def start(self) -> None:
        self._wake = asyncio.Event()
        self.root.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(self._load_history)
        self.state, self.error = "checking", None
        self._tasks = [asyncio.create_task(self._check(), name="rig-check"),
                       asyncio.create_task(self._run(), name="rig-runner")]

    async def _check(self) -> None:
        """Starting WSL and importing PyTorch there takes a few seconds, so this runs in the background;
        jobs wait for it."""
        if self.mock:
            self.state = "ready"
        else:
            try:
                await asyncio.to_thread(self.runner.check)
                self.state, self.error = "ready", None
                found = self.runner.check_result
                torch = found.get("torch") or {}
                log.info("Puppeteer is ready (%s · torch %s · %s)", self.runner.describe(), torch.get("version", "?"),
                         found.get("gpu", "GPU unknown"))
            except Exception as exc:  # noqa: BLE001
                self.state, self.error = "error", str(exc)
                log.error("%s", exc)
        self.checked_at = time.time()
        if self._wake:
            self._wake.set()

    async def recheck(self) -> None:
        if self.state != "checking":
            self.state = "checking"
            await self._check()

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self.running is not None:
            await asyncio.to_thread(self.runner.kill, self.running.id)
        for task in self._tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._tasks = []
        for job in list(self.jobs.values()):
            if not job.finished_state:
                self._finish(job, "failed", error={"code": "service_stopped", "message": "the rig service was switched off"})
        self.queue.clear()
        self.running = None
        self.state = "stopped"

    # -- history ----------------------------------------------------------------

    def _load_history(self) -> None:
        jobs = []
        for path in self.root.glob("*/job.json"):
            try:
                job = RigJob.from_json(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError) as exc:
                log.warning("skipping unreadable %s: %s", path, exc)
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

    def job_dir(self, job: RigJob | str) -> Path:
        return self.root / (job if isinstance(job, str) else job.id)

    def _save(self, job: RigJob) -> None:
        d = self.job_dir(job)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(job.to_json(), indent=1), encoding="utf-8")
        os.replace(tmp, d / "job.json")

    def _prune(self) -> None:
        keep = max(1, self.settings.rig_keep_jobs)
        finished = [j for j in self.jobs.values() if j.finished_state]
        for job in finished[: max(0, len(self.jobs) - keep)]:
            self.jobs.pop(job.id, None)
            shutil.rmtree(self.job_dir(job), ignore_errors=True)

    # -- the API ----------------------------------------------------------------

    def get(self, job_id: str) -> RigJob:
        job = self.jobs.get(job_id)
        if job is None:
            raise JobNotFound(f"no rig job {job_id!r}")
        return job

    def position(self, job: RigJob) -> int | None:
        try:
            return list(self.queue).index(job.id) + 1
        except ValueError:
            return None

    def public(self, job: RigJob) -> dict[str, Any]:
        out = job.public(self.position(job))
        if job.status == "queued" and self.state != "ready":
            out["waiting_for"] = "checking Puppeteer in WSL" if self.state == "checking" else f"the rig service is {self.state}"
        return out

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        return [self.public(j) for j in reversed(list(self.jobs.values())[-limit:])]

    def _params(self, o: dict[str, Any]) -> dict[str, Any]:
        s = self.settings
        try:
            seed = o.get("seed")
            seed = s.rig_seed if seed in (None, "") else int(seed) & 0x7FFFFFFF
            skinning = o.get("skinning")
            if isinstance(skinning, str):
                skinning = skinning.strip().lower() in ("1", "true", "yes", "on")
            skinning = s.rig_skinning if skinning is None else bool(skinning)
        except (TypeError, ValueError) as exc:
            raise InputError(f"bad parameter: {exc}") from None
        return {"approach": APPROACH["id"], "seed": seed, "skinning": skinning}

    def max_upload_bytes(self) -> int:
        return int(self.settings.rig_max_upload_mb * 1024 * 1024)

    async def submit(self, data: bytes, *, name: str = "upload.glb", options: dict[str, Any] | None = None,
                     source: str = "upload", mesh_job: str | None = None) -> RigJob:
        """Validate and queue a GLB."""
        s = self.settings
        if self.state in ("stopped", "error"):
            raise NotReadyError(f"the rig service is {self.state}" + (f": {self.error}" if self.error else ""))
        if not data:
            raise InputError("send a GLB file (the request body was empty)")
        if len(data) > self.max_upload_bytes():
            raise TooLargeError(f"the GLB is {len(data) / 1e6:.1f} MB; the limit is {s.rig_max_upload_mb:g} MB (CHS_RIG_MAX_UPLOAD_MB)")
        params = self._params(options or {})
        pending = len(self.queue) + (1 if self.running else 0)
        if pending >= s.rig_max_queue:
            raise QueueFullError(f"{pending} rig jobs are already waiting; the limit is {s.rig_max_queue}")
        try:
            await asyncio.to_thread(glbmod.read_glb, data)
        except glbmod.GlbError as exc:
            raise InputError(str(exc)) from None
        job = RigJob(id=uuid.uuid4().hex[:12], created=time.time(), name=Path(name or "upload.glb").name[:200] or "upload.glb",
                     source=source, mesh_job=mesh_job, params=params)
        job.done = asyncio.Event()
        job.files.append("input.glb")
        job.stats["input_bytes"] = len(data)

        def write() -> None:
            d = self.job_dir(job)
            d.mkdir(parents=True, exist_ok=True)
            (d / "input.glb").write_bytes(data)
            self._save(job)

        await asyncio.to_thread(write)
        self.jobs[job.id] = job
        self.queue.append(job.id)
        self._prune()
        log.info("rig job %s queued (%s, %.1f MB)", job.id, job.name, len(data) / 1e6)
        if self._wake:
            self._wake.set()
        return job

    def mesh_glb(self, mesh_job: str) -> bytes:
        """The model.glb of a 3D-mesh job (works with the mesh service switched off: it reads the files)."""
        if not mesh_job.isalnum():
            raise InputError("mesh_job must be a mesh job id")
        path = self.settings.mesh_path / mesh_job / "model.glb"
        if not path.is_file():
            raise JobNotFound(f"no finished 3D mesh job {mesh_job!r} (looked for {path})")
        return path.read_bytes()

    async def cancel(self, job_id: str) -> RigJob:
        job = self.get(job_id)
        if job.finished_state:
            return job
        job.cancel_requested = True
        if job.id in self.queue:
            self.queue.remove(job.id)
            self._finish(job, "cancelled")
        elif job is self.running:
            await asyncio.to_thread(self.runner.kill, job.id)
        return job

    def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        if not job.finished_state:
            raise JobConflict("cancel the job before deleting it")
        self.jobs.pop(job.id, None)
        shutil.rmtree(self.job_dir(job), ignore_errors=True)

    def bundle(self, job: RigJob) -> bytes:
        """rigged.glb + rig.json + rig.txt in one zip, named after the upload. Blocking: run it in a thread."""
        import io
        import zipfile

        if job.status != "done":
            raise JobConflict(f"job {job.id} is {job.status}; the bundle exists once it's done")
        d, base = self.job_dir(job), Path(job.name).stem or "model"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.write(d / "rigged.glb", f"{base}_rigged.glb", compress_type=zipfile.ZIP_STORED)  # textures are compressed already
            z.write(d / "rig.json", f"{base}_rig.json", compress_type=zipfile.ZIP_DEFLATED)
            z.write(d / "rig.txt", f"{base}_rig.txt", compress_type=zipfile.ZIP_DEFLATED)
        return buf.getvalue()

    async def wait(self, job: RigJob, timeout: float | None = None) -> RigJob:
        if not job.finished_state and job.done is not None:
            await asyncio.wait_for(job.done.wait(), timeout)
        return job

    # -- running jobs -----------------------------------------------------------

    def _finish(self, job: RigJob, status: str, error: dict[str, Any] | None = None) -> None:
        job.status, job.error, job.finished = status, error, time.time()
        if status == "done":
            job.progress, job.stage = 1.0, "done"
        self._save(job)
        self.runner.forget(job.id)
        if job.done is not None:
            job.done.set()

    async def _run(self) -> None:
        assert self._wake is not None
        while True:
            if not self.queue or self.state != "ready":
                self._wake.clear()
                if self.queue and self.state == "error":
                    for job_id in list(self.queue):
                        self.queue.remove(job_id)
                        self._finish(self.jobs[job_id], "failed", error={"code": "puppeteer_not_ready",
                                                                         "message": self.error or "Puppeteer isn't ready"})
                    continue
                try:
                    await asyncio.wait_for(self._wake.wait(), 1.0)
                except asyncio.TimeoutError:
                    pass
                continue
            job = self.jobs.get(self.queue.popleft())
            if job is None or job.finished_state:
                continue
            self.running = job
            try:
                await self._run_job(job)
            except asyncio.CancelledError:
                raise
            except (Cancelled, StepCancelled):
                self._finish(job, "cancelled")
            except StepFailed as exc:
                self._finish(job, "failed", error={"code": "puppeteer_failed", "message": exc.message, "log": exc.tail,
                                                   "stage": job.stage})
            except glbmod.GlbError as exc:
                self._finish(job, "failed", error={"code": "invalid_glb", "message": str(exc), "stage": job.stage})
            except ChsError as exc:
                self._finish(job, "failed", error={**exc.to_dict(), "stage": job.stage})
            except Exception as exc:  # noqa: BLE001
                log.exception("rig job %s failed", job.id)
                self._finish(job, "failed", error={"code": "internal_error", "message": f"{type(exc).__name__}: {exc}",
                                                   "stage": job.stage})
            finally:
                self.running = None
            if job.status != "done":
                log.info("rig job %s %s: %s", job.id, job.status, (job.error or {}).get("message", ""))

    def _enter(self, job: RigJob, stage: str) -> None:
        if job.cancel_requested:
            raise Cancelled("cancelled")
        job.stage, job.progress = stage, round(STAGE_START[stage], 4)

    def _gpu_check(self) -> None:
        need = self.settings.rig_min_free_gb
        if need <= 0:
            return
        free = self.runner.gpu_free_gb()
        if free is not None and free < need:
            raise GpuBusy(f"only {free:.1f} GB of GPU memory is free and Puppeteer wants about {need:g} GB "
                          "(CHS_RIG_MIN_FREE_GB). Switch off a GPU service for a moment (Clef, Image generation or 3D "
                          "meshes), or lower the threshold if Puppeteer fits.")

    async def _step(self, job: RigJob, name: str, folder: str, args: list[Any]) -> None:
        """One Puppeteer process, with the progress bar creeping along on its usual duration."""
        d = self.job_dir(job)
        base, share = STAGE_START[name], STAGE_SHARE[name]
        p50 = (self.timings.snapshot().get(f"{name}_ms") or {}).get("p50")
        expected = (p50 / 1000) if p50 else EXPECTED_S[name]
        t0 = time.monotonic()
        task = asyncio.ensure_future(asyncio.to_thread(self.runner.run, job.id, d, name, folder, args))
        while True:
            finished, _ = await asyncio.wait({task}, timeout=0.5)
            elapsed = time.monotonic() - t0
            job.progress = round(base + share * min(0.95, 0.9 * elapsed / max(expected, 1.0)), 4)
            if finished:
                break
        if f"{name}.log" not in job.files and (d / f"{name}.log").exists():
            job.files.append(f"{name}.log")
        job.timings[f"{name}_ms"] = round((time.monotonic() - t0) * 1000, 1)
        task.result()

    async def _run_job(self, job: RigJob) -> None:
        job.status, job.started, job.progress = "running", time.time(), 0.0
        self._save(job)
        d = self.job_dir(job)
        t_job = time.perf_counter()

        # 1. prepare
        self._enter(job, "prepare")
        t0 = time.perf_counter()
        prep = await asyncio.to_thread(self._prepare, d)
        job.timings["prepare_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        job.stats.update(prep.stats())
        self._save(job)

        # 2. skeleton
        self._enter(job, "skeleton")
        if self.mock:
            t0 = time.perf_counter()
            await asyncio.sleep(self.settings.rig_mock_delay_s)
            rig = rigdata.mock_skeleton(prep.V)
            job.timings["skeleton_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        else:
            await asyncio.to_thread(self._gpu_check)
            folder, args = self.runner.skeleton_args(job.params["seed"])
            await self._step(job, "skeleton", folder, args)
            rig = self._read_skeleton(d)
        job.stats["joints"] = len(rig["names"])

        # 3. skinning (falls back to geometric weights rather than failing the job)
        self._enter(job, "skinning")
        W, source, note = None, "geometric", ""
        if not job.params["skinning"]:
            note = "Puppeteer's skinning was switched off for this job, so the weights are geometric (distance to bones)."
        elif self.mock:
            note = "Mock mode: geometric weights (distance to bones)."
        else:
            skel_in, out = d / "skin" / "skel_in", d / "skin" / "out"
            shutil.rmtree(d / "skin", ignore_errors=True)
            skel_in.mkdir(parents=True)
            out.mkdir(parents=True)
            rigdata.write_rig_txt(skel_in / f"{MESH_NAME}.txt", rig)
            try:
                await asyncio.to_thread(self._gpu_check)
                folder, args = self.runner.skin_args(20000 + secrets.randbelow(20000))
                await self._step(job, "skinning", folder, args)
                W = await asyncio.to_thread(rigdata.read_puppeteer_skin, out, rig, len(prep.V))
                if W is not None:
                    source = "puppeteer"
                else:
                    note = "Puppeteer's skin weights didn't line up with the mesh, so geometric weights were used."
            except StepCancelled:
                raise
            except (StepFailed, GpuBusy) as exc:
                note = f"Geometric weights were used because skinning didn't run: {exc.message}."
                if isinstance(exc, StepFailed) and exc.tail:
                    job.stats["skin_log_tail"] = exc.tail
            if job.cancel_requested:
                raise Cancelled("cancelled")
        if W is None:
            t0 = time.perf_counter()
            W = await asyncio.to_thread(rigdata.geometric_skin, prep.V, rig)
            job.timings.setdefault("skinning_ms", round((time.perf_counter() - t0) * 1000, 1))
        if note:
            log.info("rig job %s: %s", job.id, note)
        job.stats.update(skin_weights=source, skin_note=note or None)

        # 4. export
        self._enter(job, "export")
        t0 = time.perf_counter()
        summary = await asyncio.to_thread(self._export, job, d, prep, rig, W, source, note)
        job.timings["export_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        job.stats.update(summary)
        for name in ("rigged.glb", "rig.json", "rig.txt"):
            if name not in job.files:
                job.files.append(name)
        job.timings["job_ms"] = round((time.perf_counter() - t_job) * 1000, 1)
        self.jobs_total += 1
        self.timings.add(job_ms=job.timings["job_ms"], skeleton_ms=job.timings.get("skeleton_ms") if not self.mock else None,
                         skinning_ms=job.timings.get("skinning_ms") if source == "puppeteer" else None)
        self._finish(job, "done")
        log.info("rig job %s done in %.1f s: %d joints, %s weights, %s vertices", job.id, job.timings["job_ms"] / 1000,
                 job.stats["joints"], source, job.stats.get("vertices"))

    # -- the blocking parts (run in threads) -----------------------------------

    @staticmethod
    def _prepare(d: Path) -> glbmod.Prepared:
        prep = glbmod.prepare((d / "input.glb").read_bytes())
        (d / "mesh").mkdir(exist_ok=True)
        glbmod.write_obj(d / "mesh" / f"{MESH_NAME}.obj", prep.V, prep.F)
        return prep

    @staticmethod
    def _read_skeleton(d: Path) -> dict[str, Any]:
        res = d / "skeleton" / APPROACH["id"]
        hits = sorted(res.glob(f"{MESH_NAME}*_pred.txt")) or sorted((d / "skeleton").rglob("*_pred.txt"))
        if not hits:
            raise StepFailed(f"Puppeteer finished but wrote no skeleton (*_pred.txt) in {res}")
        rig = rigdata.parse_rig_txt(hits[0])
        if len(rig["names"]) < 2:
            raise StepFailed(f"Puppeteer predicted only {len(rig['names'])} joint for this mesh; there is nothing to rig")
        return rig

    def _export(self, job: RigJob, d: Path, prep: glbmod.Prepared, rig: dict[str, Any], W: np.ndarray, source: str,
                note: str) -> dict[str, Any]:
        idx, w = rigdata.top4(W)
        st = prep.stats()
        kept = [x for x in ("textures" if st["textured"] else None, "vertex colours" if st["vertex_colors"] else None) if x]
        kept.append("materials")
        look_text = "The file's own " + (", ".join(kept[:-1]) + " and " + kept[-1] if len(kept) > 1 else kept[0]) + " are kept."
        files = {"glb": "rigged.glb", "json": "rig.json", "txt": "rig.txt"}
        mesh_info = {"vertices": st["vertices"], "welded_vertex_count": st["welded_vertices"], "welded_face_count": st["faces"],
                     "welded_note": "Puppeteer works on a welded copy (mesh/model.obj); the skin lines in rig.txt use its vertex order.",
                     "look": look_text,
                     "glb_meshes": [{"name": prep.glb.gltf["meshes"][it.mesh].get("name"), "primitive": it.prim,
                                     "vertex_count": int(len(it.positions))} for it in prep.items]}
        approach = {k: APPROACH[k] for k in ("id", "name", "joint_token", "seq_shuffle", "num_beams")}
        approach.update(checkpoint=self.settings.rig_skeleton_checkpoint, seed=job.params["seed"])
        lo, hi = prep.V.min(0), prep.V.max(0)
        doc = rigdata.rig_document(rig, lo, hi, source_file=job.name, approach=approach, skin_source=source,
                                   files=files, mesh=mesh_info)
        doc["skin_note"] = note or None
        doc["job"] = job.id
        data, summary = glbmod.build_rigged_glb(prep, rig, idx, w, extras={"core_rig": doc})
        if summary["notes"]:
            doc["mesh"]["changes"] = summary["notes"]
        (d / "rigged.glb.tmp").write_bytes(data)
        os.replace(d / "rigged.glb.tmp", d / "rigged.glb")
        (d / "rig.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        rigdata.write_rig_txt(d / "rig.txt", rig, idx, w)
        return {"bytes": len(data), "look": look_text, "ik_chains": [c["name"] for c in doc["ik_chains"]],
                "labels": {k: sum(1 for j in doc["skeleton"]["joints"] if j["label"] == k)
                           for k in ("leg", "arm", "head", "tail", "spine")},
                "changes": summary["notes"], "transforms_baked": summary["transforms_baked"]}

    # -- reporting --------------------------------------------------------------

    def info(self, gpu: bool = True) -> dict[str, Any]:
        """``gpu=True`` asks nvidia-smi for free memory: blocking, so call it in a thread then."""
        counts: dict[str, int] = {}
        for j in self.jobs.values():
            counts[j.status] = counts.get(j.status, 0) + 1
        s, found = self.settings, self.runner.check_result
        return {
            "state": self.state, "error": self.error, "mock": self.mock,
            "approach": {**APPROACH, "checkpoint": s.rig_skeleton_checkpoint},
            "puppeteer": {"runner": self.runner.mode, "where": self.runner.describe(), "distro": self.runner.distro,
                          "conda_env": s.rig_conda_env, "python": s.rig_python, "torch": found.get("torch"),
                          "gpu": found.get("gpu"), "check": found, "checked_at": self.checked_at,
                          "skinning_checkpoint": s.rig_skin_checkpoint},
            "running": self.public(self.running) if self.running else None,
            "queued": len(self.queue), "jobs": counts, "jobs_done_this_run": self.jobs_total,
            "timings": self.timings.snapshot(),
            "gpu_free_gb": self.runner.gpu_free_gb() if gpu and not self.mock else None,
            "defaults": {"seed": s.rig_seed, "skinning": s.rig_skinning, "min_free_gb": s.rig_min_free_gb},
            "limits": {"max_upload_mb": s.rig_max_upload_mb, "max_queue": s.rig_max_queue, "step_timeout_s": s.rig_step_timeout_s},
        }
