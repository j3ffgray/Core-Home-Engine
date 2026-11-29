"""One retarget, start to finish, with no server around it: files in, animated GLB and report out.
The job engine runs :func:`retarget` in a worker thread; the live session uses :func:`load_rig`."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..motion import formats
from . import bake as bakemod
from . import glbio
from .solve import RetargetError, Retargeter, Skeleton, bonemap_info


@dataclass
class Rig:
    glb: glbio.Glb
    skeleton: Skeleton
    bonemap: dict[str, Any]


def read_bonemap(source: Any) -> dict[str, Any]:
    """core-bonemap v1 as a dict, checked by ``formats.load_bonemap``; refused when it isn't a humanoid."""
    if isinstance(source, Path):
        source = source.read_bytes()
    if isinstance(source, (bytes, bytearray)):
        try:
            source = json.loads(bytes(source).decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise RetargetError(f"the bone map isn't JSON: {exc}") from None
    if not isinstance(source, dict):
        raise RetargetError("the bone map must be a JSON object (core-bonemap v1)")
    try:
        doc = formats.load_bonemap(source).to_dict()
    except formats.FormatError as exc:
        raise RetargetError(f"bad bone map: {exc}") from None
    bonemap_info(doc)  # refuses a not-humanoid map with a clear message
    return doc


def load_rig(glb_bytes: bytes, bonemap_source: Any) -> Rig:
    g = glbio.read_glb(glb_bytes)
    bm = read_bonemap(bonemap_source)
    wanted = {b for bones in (bm.get("map") or {}).values() for b in (bones if isinstance(bones, list) else [bones])}
    return Rig(g, glbio.skeleton_from_glb(g, wanted), bm)


def read_motion(path: Path) -> formats.Motion:
    try:
        return formats.load_motion(Path(path).read_bytes())
    except formats.FormatError as exc:
        raise RetargetError(f"bad motion: {exc}") from None


def retarget(glb: Path | bytes, bonemap: Path | bytes | dict, motion: Path | formats.Motion, *, clip_name: str = "Retargeted",
             fps: float = 30.0, root_motion: bool = True, foot_ik: bool = True, loop_crossfade_s: float = 0.0,
             keep_existing_clips: bool = True, max_frames: int | None = None,
             stage: Callable[[str], None] | None = None, progress: Callable[[float], None] | None = None,
             ) -> tuple[bytes, dict[str, Any]]:
    """The whole job. Returns (animated GLB bytes, report). Raises RetargetError for bad inputs."""
    stage = stage or (lambda _s: None)
    progress = progress or (lambda _p: None)
    t0 = time.perf_counter()
    stage("read")
    rig = load_rig(glb if isinstance(glb, (bytes, bytearray)) else Path(glb).read_bytes(), bonemap)
    m = motion if isinstance(motion, formats.Motion) else read_motion(Path(motion))
    if m.num_frames < 1:
        raise RetargetError("the motion has no frames")
    source_fps, source_frames = m.fps, m.num_frames
    if abs(m.fps - fps) > 1e-6:
        m = formats.resample(m, fps)
    if max_frames and m.num_frames > max_frames:
        raise RetargetError(f"the motion has {m.num_frames} frames at {fps:g} fps; the limit is {max_frames} "
                            "(CHS_RETARGET_MAX_FRAMES)")
    progress(0.1)
    t_read = time.perf_counter()

    stage("solve")
    rt = Retargeter(rig.skeleton, rig.bonemap, m.rest_local_pos, m.rest_local_rot, soma_names=list(m.joint_names),
                    soma_parents=[int(p) for p in m.parents], foot_ik=foot_ik)
    slide: dict[str, Any] = {}
    hips_t, local_rot = rt.solve_clip(m, foot_ik=foot_ik, report=slide)
    if not root_motion:
        hips_t = rt.in_place(hips_t)
    loop_frames = int(round(max(0.0, loop_crossfade_s) * fps))
    if loop_frames:
        hips_t, local_rot = bakemod.loop_crossfade(hips_t, local_rot, loop_frames)
    progress(0.6)
    t_solve = time.perf_counter()

    stage("bake")
    data, baked = bakemod.bake(rig.glb, rig.skeleton, fps=fps, local_rot=local_rot, bones=rt.animated, hips=rt.hips,
                               hips_t=hips_t, clip_name=clip_name, keep_existing_clips=keep_existing_clips)
    progress(0.95)
    summary = rt.summary()
    report = {
        "format": "core-retarget-report", "version": 1,
        "clip": {"name": clip_name, "fps": fps, "frames": baked["frames"], "duration_s": baked["duration_s"],
                 "source_fps": source_fps, "source_frames": source_frames,
                 "root_motion": root_motion, "loop_crossfade_frames": loop_frames},
        "scale": summary["scale"],
        "hips": summary["hips"],
        "bones": summary["bones"],
        "mapped": summary["mapped"],
        "unmapped": summary["unmapped"],
        "spread": summary["spread"],
        "rest_correction_deg": summary["rest_correction_deg"],
        "frame": summary["frame"],
        "foot_slide_m": slide.get("foot_slide_m", {"before": 0.0, "after": 0.0}),
        "animations": baked["clips"],
        "dropped_clips": baked["dropped_clips"],
        "channels": baked["channels"],
        "bytes": baked["bytes"],
        "foot_ik": {"enabled": bool(foot_ik), "legs": summary["foot_ik_legs"], **slide.get("foot_ik", {})},
        "warnings": summary["warnings"] + _ik_warnings(slide.get("foot_ik", {}), fps)
                    + ([] if rt.soma_leg_length else ["the bone map has no leg_length: root travel uses its scale.ratio, "
                                                      "measured against the default SOMA rest, not this motion's"]),
        "timings_ms": {"read": round((t_read - t0) * 1000, 1), "solve": round((t_solve - t_read) * 1000, 1),
                       "bake": round((time.perf_counter() - t_solve) * 1000, 1)},
    }
    return data, report


def _ik_warnings(ik: dict[str, Any], fps: float) -> list[str]:
    out = []
    if ik.get("hips_lowered_frames"):
        out.append(f"the hips were lowered on {ik['hips_lowered_frames']} frames (up to {ik['max_hips_drop_m'] * 100:.1f} cm) "
                   "so planted feet stay within the legs' reach")
    if ik.get("unreachable_frames"):
        out.append(f"on {ik['unreachable_frames']} frames a planted foot was out of reach even so; it lifts or slides there")
    return out


def live_frame_size(joints: int = 30) -> int:
    """Floats in one live input frame: root xyz, a quaternion per SOMA joint, four contacts."""
    return 3 + 4 * joints + 4


def decode_frame(data: bytes, joints: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = live_frame_size(joints)
    if len(data) != 4 * n:
        raise RetargetError(f"a live frame is {n} float32 ({4 * n} bytes): root xyz, {joints} quaternions xyzw, "
                            f"4 contacts; got {len(data)} bytes")
    v = np.frombuffer(data, dtype="<f4").astype(np.float64)
    if not np.isfinite(v).all():
        raise RetargetError("a live frame has NaN or infinite values")
    return v[3:3 + 4 * joints].reshape(joints, 4), v[:3], v[3 + 4 * joints:]
