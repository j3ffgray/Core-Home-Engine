"""Turning a request into what the worker generates: key poses resolved and placed, segment lengths chosen.

Everything a pose source can name is resolved here, in CORE, so the worker gets plain arrays:

* ``{"library": name, "frame"?}``: a library pose or clip frame (see ``library``);
* ``{"motion": "core://...", "t": s}``: a core-motion file (any service's job) at time ``t``;
* ``{"inline": base64}``: 30 SOMA local quaternions; the root height puts the feet on the ground.

A key becomes a *target*: a 4-frame window placed with its first frame's root over ``at`` = [x, z] facing
``facing_deg`` (0 = +Z, 90 = +X), plus the allowed generation lengths. A key with ``t`` fixes its
segment's length (MotionBricks makes 24 to 64 frames per generation; longer gaps wait first).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ChsError, InputError
from ..jobs import resolve_input
from ..motion import formats
from . import library as lib
from . import synth

IK_NAMES = {"left_hand": 1, "right_hand": 2, "left_foot": 4, "right_foot": 8, "hands": 3, "feet": 12, "all": 15}
FPS = synth.FPS


def ik_mask(value: Any) -> int:
    """``ik_pins`` as MotionBricks' IKPin bits: an int, or names (left_hand, right_hand, left_foot, right_foot,
    hands, feet, all)."""
    if value in (None, "", [], 0):
        return 0
    if isinstance(value, bool):
        raise InputError("ik_pins must be a number or a list of names")
    if isinstance(value, int):
        if not 0 <= value <= 15:
            raise InputError("ik_pins must be between 0 and 15")
        return value
    names = [value] if isinstance(value, str) else list(value)
    mask = 0
    for n in names:
        if str(n).lower() not in IK_NAMES:
            raise InputError(f"unknown ik pin {n!r}; use {', '.join(IK_NAMES)}")
        mask |= IK_NAMES[str(n).lower()]
    return mask


def ground_root(local_rot: np.ndarray) -> np.ndarray:
    """A root position over the origin with the feet of ``local_rot`` on the rest pose's ground."""
    parents = formats.SOMA30_PARENTS
    rpos, rrot = lib.rest()
    feet = [formats.SOMA30_INDEX[n] for n in formats.CONTACT_JOINTS]
    rest_w, _ = synth.fk(parents, rpos, rrot)
    root = rpos[0].copy()
    root[0] = root[2] = 0.0
    posed_w, _ = synth.fk(parents, rpos, np.asarray(local_rot, dtype=np.float64), root)
    root[1] += float(rest_w[feet, 1].min() - posed_w[feet, 1].min())
    return root


def jsonable(window: dict[str, np.ndarray]) -> dict[str, Any]:
    return {"local_rot": np.round(np.asarray(window["local_rot"], dtype=np.float64), 6).tolist(),
            "root_pos": np.round(np.asarray(window["root_pos"], dtype=np.float64), 6).tolist()}


def motion_frames(m: formats.Motion) -> dict[str, np.ndarray]:
    """A SOMA30 motion's frames at 30 Hz, rotations in the identity-rest convention (``synth.identity_rest``)."""
    if list(m.joint_names) != list(formats.SOMA30_JOINTS):
        raise InputError("MotionBricks reads SOMA30 motions; this one has another skeleton")
    if abs(m.fps - FPS) > 1e-6:
        m = formats.resample(m, FPS)
    rot = synth.identity_rest(m.local_rot, m.rest_local_rot, formats.SOMA30_PARENTS)
    return {"local_rot": np.asarray(rot, np.float64), "root_pos": np.asarray(m.root_pos, np.float64),
            "contacts": np.asarray(m.foot_contacts, np.float64), "fps": float(FPS)}


class Resolver:
    """Resolves pose sources for one job (or live session), caching fetched motions."""

    def __init__(self, app: Any, library: lib.PoseLibrary, workdir: Path, max_bytes: int = 256 * 1024 * 1024) -> None:
        self.app = app
        self.library = library
        self.workdir = Path(workdir)
        self.max_bytes = max_bytes
        self.motions: dict[str, dict[str, np.ndarray]] = {}
        self.evaluation_only = False
        self.sources: list[str] = []
        self.fallbacks: list[dict[str, Any]] = []

    async def motion(self, uri: str) -> dict[str, np.ndarray]:
        if uri not in self.motions:
            dest = self.workdir / f"pose-src-{len(self.motions)}"
            path = await resolve_input(self.app, uri, dest, max_bytes=self.max_bytes)
            try:
                m = formats.load_motion(path)
            except formats.FormatError as exc:
                raise InputError(f"{uri}: {exc}") from None
            if (m.meta or {}).get("evaluation_only"):
                self.evaluation_only = True
            self.motions[uri] = motion_frames(m)
        return self.motions[uri]

    async def pose(self, source: Any, where: str = "pose") -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """A pose source -> (window in its own placement, info)."""
        if isinstance(source, str):
            source = {"library": source}
        if not isinstance(source, dict):
            raise InputError(f"{where} must be a pose source: {{library}}, {{motion, t}} or {{inline}}")
        try:
            formats._pose_source(source, where)  # the contract's own check
        except formats.FormatError as exc:
            raise InputError(str(exc)) from None
        if "library" in source:
            window, info = self.library.window(source["library"], source.get("frame"))
            if info.get("evaluation_only"):
                self.evaluation_only = True
            self.sources.append(f"library:{source['library']}")
            return window, info
        if "motion" in source:
            clip = await self.motion(source["motion"])
            frames = clip["root_pos"].shape[0]
            f = int(round(float(source["t"]) * FPS))
            if f >= frames:
                raise InputError(f"{where}: t = {source['t']} s is past the end of {source['motion']} "
                                 f"({(frames - 1) / FPS:.2f} s)")
            self.sources.append(source["motion"])
            return lib.clip_window(clip, f), {"name": source["motion"], "still": frames == 1, "evaluation_only": False}
        q = formats.decode_inline_pose(source["inline"]).astype(np.float64)
        self.sources.append("inline")
        return synth.still_window(q, ground_root(q)), {"name": "inline", "still": True, "evaluation_only": False}

    async def placed(self, key: dict[str, Any], where: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        source = key.get("pose")
        try:
            window, info = await self.pose(source, f"{where}.pose")
        except ChsError as exc:
            # Kimodo's keys point at its motion and carry the frame's rotations as a key-level "inline" copy: use
            # it when the motion can't be had (the job was pruned, the service is off, another CORE is away).
            inline = key.get("inline")
            if not (isinstance(source, dict) and "motion" in source and isinstance(inline, str)):
                raise
            window, info = await self.pose({"inline": inline}, f"{where}.inline")
            self.fallbacks.append({"key": where, "motion": source.get("motion"), "reason": exc.code,
                                   "message": exc.message[:200]})
        at = key.get("at")
        if at is not None and (not isinstance(at, (list, tuple)) or len(at) != 2):
            raise InputError(f"{where}.at must be [x, z]")
        facing = key.get("facing_deg")
        return synth.place_window(window, at, 0.0 if facing is None and at is not None else facing), info


def keys_from_input(path: Path | None, inline: Any) -> list[dict[str, Any]]:
    """The key list from a core-posekeys file (or a bare JSON list of keys), or from the request itself."""
    data: Any = inline
    if path is not None:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            raise InputError("keys must be a core-posekeys JSON file") from None
    if data is None:
        return []
    if isinstance(data, list):
        data = {"format": formats.POSEKEYS_FORMAT, "version": 1, "skeleton": "soma30", "keys": data}
    try:
        pk = formats.load_posekeys(data)
    except formats.FormatError as exc:
        raise InputError(f"keys: {exc}") from None
    return [k.to_dict() for k in pk.keys]


def segment_plan(keys: list[dict[str, Any]], tokens: tuple[int, ...], has_context: bool) -> list[dict[str, Any]]:
    """Per key: allowed token counts, frames to wait before setting off, hold frames, and how late it lands.

    A key with ``t`` (seconds from the start of the new motion) fixes the length of the move into it: the gap
    since the previous key's planned end (its arrival plus its hold) becomes wait frames plus one generation of
    6 to 16 tokens. A gap under 24 frames (MotionBricks' shortest generation) can't be met: that key lands late
    (``late_frames``) and later keys make the time up where their gaps allow. Keys without ``t`` let the model
    pick from ``tokens``, after which later times can't be honoured exactly."""
    out = []
    planned: int | None = 0 if has_context else None  # frame where the previous key's hold ends (if known)
    origin = 0.0  # without a context the first key is frame 0, whatever its t says
    for i, k in enumerate(keys):
        hold = int(round(float(k.get("hold_s") or 0.0) * FPS))
        item: dict[str, Any] = {"tokens": list(tokens), "wait_frames": 0, "hold_frames": hold, "fixed": False,
                                "late_frames": None}
        t = k.get("t")
        if i == 0 and not has_context:
            origin = float(t) if t is not None else 0.0
            planned = 1 + hold
            item["late_frames"] = 0 if t is not None else None
            out.append(item)
            continue
        if t is not None and planned is not None:
            want = int(round((float(t) - origin) * FPS))  # the frame the key should be reached on
            gap = want - planned + 1
            n = max(synth.MIN_TOKENS, min(synth.MAX_TOKENS, gap // synth.POSES_PER_TOKEN))
            wait = max(0, gap - n * synth.POSES_PER_TOKEN)
            arrive = planned + wait + n * synth.POSES_PER_TOKEN - 1
            item.update(tokens=[n], wait_frames=wait, fixed=True, late_frames=max(0, arrive - want))
            planned = arrive + 1 + hold
        else:
            planned = None
        out.append(item)
    return out


async def plan_keys(res: Resolver, keys: list[dict[str, Any]], *, tokens: tuple[int, ...], ik: int,
                    context: dict[str, np.ndarray] | None) -> list[dict[str, Any]]:
    if not keys:
        raise InputError("keys mode needs key poses: a keys input (core-posekeys) or a keys list")
    segs = segment_plan(keys, tokens, context is not None)
    targets = []
    for i, (k, seg) in enumerate(zip(keys, segs)):
        window, info = await res.placed(k, f"keys[{i}]")
        pins = ik_mask((k.get("ik_pins") if k.get("ik_pins") is not None else ik))
        targets.append({"window": window, "tokens": seg["tokens"], "wait_frames": seg["wait_frames"],
                        "hold_frames": seg["hold_frames"], "still": bool(info.get("still")),
                        "num_poses": 1 if info.get("still") else 4, "ik_pins": pins, "transition_early_by_frames": 0,
                        "source": info.get("name"), "t": k.get("t"), "late_frames": seg["late_frames"]})
    return targets


async def plan_primitives(res: Resolver, prims: list[dict[str, Any]], *, tokens: tuple[int, ...],
                          ik: int) -> list[dict[str, Any]]:
    """Each primitive expanded into its key targets, placed at its ``at`` / ``facing_deg``."""
    if not prims:
        raise InputError("primitive mode needs primitives: [{name, at, facing_deg}]")
    targets = []
    for i, p in enumerate(prims):
        if not isinstance(p, dict) or not p.get("name"):
            raise InputError(f"primitives[{i}] needs a name")
        at = p.get("at") or [0.0, 0.0]
        facing = float(p.get("facing_deg") or 0.0)
        turn = synth.qyaw(facing)
        origin = np.array([float(at[0]), 0.0, float(at[1])])
        for item in res.library.primitive(str(p["name"]), p.get("variation")):
            if "key" in item:
                k = dict(item["key"])
                local = np.array([float(k["at"][0]), 0.0, float(k["at"][1])])
                spot = origin + synth.qrot(turn, local)
                k["at"] = [float(spot[0]), float(spot[2])]
                k["facing_deg"] = facing + float(k.get("facing_deg") or 0.0)
                window, info = await res.placed(k, f"primitives[{i}]")
                params = {"tokens": list(tokens), "num_poses": 1 if info.get("still") else 4,
                          "transition_early_by_frames": 0, "ik_pins": ik}
                hold = int(round(float(k.get("hold_s") or 0.0) * FPS))
            else:
                window = synth.transform_window(item["window"], turn, origin)
                info = item["info"]
                params = dict(item["params"])
                params["ik_pins"] = params.get("ik_pins") or ik
                hold = int(item.get("hold_frames") or 0)
                if info.get("evaluation_only"):
                    res.evaluation_only = True
            targets.append({"window": window, "wait_frames": 0, "hold_frames": hold, "still": bool(info.get("still")),
                            "source": f"{p['name']}:{info.get('name')}", **params})
    return targets


def normalise_timeline(timeline: list[dict[str, Any]], start_heading: float) -> list[dict[str, Any]]:
    if not timeline:
        raise InputError("locomotion mode needs a timeline: [{t, speed, heading_deg, style?}]")
    out = []
    last_heading = start_heading
    for i, e in enumerate(timeline):
        if not isinstance(e, dict):
            raise InputError(f"timeline[{i}] must be an object")
        try:
            t = float(e.get("t", 0.0))
            speed = float(e.get("speed", 0.0))
            heading = float(e["heading_deg"]) if e.get("heading_deg") is not None else last_heading
        except (TypeError, ValueError):
            raise InputError(f"timeline[{i}]: t, speed and heading_deg must be numbers") from None
        if t < 0 or not 0 <= speed <= 8 or not math.isfinite(heading):
            raise InputError(f"timeline[{i}]: t >= 0, 0 <= speed <= 8 m/s")
        last_heading = heading
        out.append({"t": t, "speed": speed, "heading_deg": heading, "style": e.get("style"), "gait": e.get("gait")})
    out.sort(key=lambda e: e["t"])
    return out


def gait_windows(library: lib.PoseLibrary, styles: set[str | None]) -> dict[str, dict[str, Any]]:
    """Clips to use as locomotion targets (MotionBricks' locomotion loop places 4 frames of a gait ahead of
    the character): for each style, the gait clips nearest a walk, a jog and a run."""
    out: dict[str, dict[str, Any]] = {}
    for style in styles:
        for speed in (1.3, 2.5, 4.0):
            e = library.gait_entry(speed, style)
            if e is None or e["name"] in out:
                continue
            window, info = library.window(e["name"], int(e.get("frame") or min(30, max(0, int(e.get("frames") or 1) - 4))))
            out[e["name"]] = {"window": jsonable(window), "speed_mps": e.get("speed_mps"),
                              "evaluation_only": bool(info.get("evaluation_only"))}
    return out
