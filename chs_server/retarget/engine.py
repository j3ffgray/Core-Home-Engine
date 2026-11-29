"""Retarget jobs: a rigged GLB + its bone map + a SOMA motion → the GLB with the motion baked in.

How a job runs (all CPU, numpy; a few hundred ms for a minute of motion)
------------------------------------------------------------------------
1. **read**: the GLB's skeleton (the skin holding the mapped bones), the bone map (core-bonemap v1)
   and the motion (core-motion v1, resampled to ``fps`` when it differs).
2. **solve**: every frame's SOMA pose onto the character's bones (see ``solve.py``): world-space
   rest deltas, joints spread over long chains, root motion scaled by ``bonemap.scale.ratio``, and
   two-bone foot IK pinning planted feet (``foot_ik``).
3. **bake**: a copy of the GLB with one more animation (``clip_name``): a LINEAR rotation channel
   per mapped bone and a translation channel on the hips. With ``root_motion`` false the hips keep
   their bob but not their travel (the clip plays on the spot). ``keep_existing_clips`` false drops
   the file's own clips; a clip already named ``clip_name`` is always replaced.

Files: ``animated.glb`` and ``report.json`` (scale, mapped / unmapped bones, rest corrections,
foot slide before / after IK in metres, warnings). The inputs stay in ``in/``.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..errors import ChsError, InputError
from ..jobs import Job, JobContext, JobEngine
from . import core
from .settings import RetargetSettings
from .solve import RetargetError


class TooManySessions(ChsError):
    status_code = 429
    code = "too_many_sessions"


class RetargetFailed(ChsError):
    """The inputs were accepted but don't retarget (a skeleton the bone map doesn't fit, a bad frame...)."""
    status_code = 422
    code = "retarget_failed"


class RetargetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    glb: str | None = Field(None, description="The rigged GLB: a core://, http(s):// or data: URL (or upload it as 'glb')")
    bonemap: str | None = Field(None, description="Its core-bonemap v1 JSON (URI, or upload as 'bonemap')")
    motion: str | None = Field(None, description="A core-motion v1 .npz (URI, or upload as 'motion')")
    clip_name: str = Field("Retargeted", min_length=1, max_length=64, description="Name of the new animation")
    fps: float = Field(30.0, gt=0, le=240, description="Frame rate of the baked clip (the motion is resampled)")
    root_motion: bool = Field(True, description="false: the clip plays on the spot (the hips keep their bob)")
    foot_ik: bool | None = Field(None, description="Pin planted feet with two-bone IK (default CHS_RETARGET_FOOT_IK)")
    loop_crossfade_s: float = Field(0.0, ge=0, le=10, description="Fold this much of the end onto the start so it loops")
    keep_existing_clips: bool = Field(True, description="Keep the GLB's own animations next to the new one")


class RetargetEngine(JobEngine):
    service_id = "retarget"
    files = {"animated.glb": "model/gltf-binary", "report.json": "application/json"}
    main_file = "animated.glb"
    file_inputs = {"glb": "the rigged GLB (with a skin)", "bonemap": "its core-bonemap v1 JSON",
                   "motion": "a core-motion v1 .npz on the SOMA skeleton"}
    outputs = {"animated.glb": "glb", "report.json": "core-retarget-report"}
    request_model = RetargetRequest
    stages = ("read", "solve", "bake")

    def __init__(self, settings: Any, app: Any, rs: RetargetSettings | None = None) -> None:
        self.rs = rs or RetargetSettings()
        super().__init__(settings, app, root=self.rs.path(settings.data_dir), keep_jobs=self.rs.keep_jobs,
                         max_queue=self.rs.max_queue, job_timeout_s=self.rs.job_timeout_s, concurrency=1)
        self.max_input_bytes = int(self.rs.max_upload_mb * 1024 * 1024)
        self.live: dict[str, Any] = {}  # session id -> RetargetLiveSession
        self.live_frames = 0

    def validate(self, params: dict[str, Any]) -> dict[str, Any]:
        p = super().validate(params)
        if p.get("foot_ik") is None:
            p["foot_ik"] = bool(self.rs.foot_ik)
        p["clip_name"] = p["clip_name"].strip() or "Retargeted"
        return p

    async def accept(self, job: Job) -> None:
        """Read the three inputs once at submit time, so a wrong file fails with a 400 straight away."""
        d = self.job_dir(job)

        def check() -> None:
            rig = core.load_rig((d / job.inputs["glb"]).read_bytes(), d / job.inputs["bonemap"])
            m = core.read_motion(d / job.inputs["motion"])
            from .solve import Retargeter

            Retargeter(rig.skeleton, rig.bonemap, m.rest_local_pos, m.rest_local_rot, soma_names=list(m.joint_names),
                       soma_parents=[int(p) for p in m.parents])

        try:
            await asyncio.to_thread(check)
        except RetargetError as exc:
            raise InputError(str(exc)) from None
        for name in self.file_inputs:  # don't keep megabytes of data: URL in job.json
            v = job.params.get(name)
            if isinstance(v, str) and v.startswith("data:"):
                job.params[name] = v.split(",", 1)[0] + ",…"

    async def run(self, ctx: JobContext) -> None:
        p = ctx.params
        loop = asyncio.get_running_loop()

        def stage(name: str) -> None:
            ctx.check_cancelled()
            loop.call_soon_threadsafe(ctx.stage, name)

        def progress(value: float) -> None:
            ctx.check_cancelled()
            loop.call_soon_threadsafe(ctx.progress, value)

        try:
            data, report = await asyncio.to_thread(
                core.retarget, ctx.input("glb"), ctx.input("bonemap"), ctx.input("motion"), clip_name=p["clip_name"],
                fps=float(p["fps"]), root_motion=bool(p["root_motion"]), foot_ik=bool(p["foot_ik"]),
                loop_crossfade_s=float(p["loop_crossfade_s"] or 0.0), keep_existing_clips=bool(p["keep_existing_clips"]),
                max_frames=self.rs.max_frames, stage=stage, progress=progress)
        except RetargetError as exc:
            raise RetargetFailed(str(exc)) from None
        await asyncio.sleep(0)  # let the queued stage/progress events go out first
        ctx.add_file("animated.glb").write_bytes(data)
        ctx.add_file("report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        for k, v in report["timings_ms"].items():
            ctx.job.timings[f"{k}_ms"] = v
        ctx.job.stats.update({
            "frames": report["clip"]["frames"], "fps": report["clip"]["fps"], "duration_s": report["clip"]["duration_s"],
            "bones": report["bones"], "mapped": len(report["mapped"]), "hips": report["hips"],
            "scale": report["scale"].get("ratio"), "foot_slide_m": report["foot_slide_m"],
            "animations": report["animations"], "warnings": report["warnings"], "bytes": len(data),
        })

    def info(self) -> dict[str, Any]:
        out = super().info()
        out["live"] = {"sessions": len(self.live), "max": self.rs.max_live_sessions, "frames": self.live_frames}
        out["settings"] = {"foot_ik": self.rs.foot_ik, "max_upload_mb": self.rs.max_upload_mb, "max_frames": self.rs.max_frames}
        return out
