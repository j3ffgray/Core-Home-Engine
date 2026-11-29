"""The pose library: named poses, clips and primitives that key poses and live sessions refer to.

Where entries come from
-----------------------
* **Your library** (``CHS_MOTIONBRICKS_LIBRARY_DIR``, default ``<data_dir>/motion/library``): SOMA BVH clips
  (``*.bvh``, SOMA 30- or 77-joint names), MotionBricks Smart Primitives (``*.smart_primitive.json``), and what
  ``POST /v1/motionbricks/library`` saved (``*.motion.npz`` poses and clips, ``*.keys.json`` key lists).
* **MotionBricks' bundled samples** (``<repo_dir>/assets``), only with ``CHS_MOTIONBRICKS_ALLOW_SAMPLES=true``:
  their licence allows evaluation only, so a job that uses one is tagged ``meta.evaluation_only = true``.
* **Built-ins**: a few procedural poses (``idle``, ``tpose``, ``crouch``, ``arms_up``) and primitives (``squat``,
  ``reach_up``), so mock mode and tests work with an empty library.

Everything found is indexed by name, kind, gait, style and speed in ``<library_dir>/index.json``, rebuilt
whenever a file changes. A *window* (see ``synth``) is what an entry gives a key: 4 frames from a clip (so the
target carries velocity), or one pose repeated.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ChsError, InputError
from ..motion import formats
from . import synth

log = logging.getLogger("chs_server.motionbricks.library")

INDEX_VERSION = 1
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")
GAITS = ("idle", "walk", "jog", "run", "sprint", "crouch", "jump", "sit", "turn", "avoid")
SPEED_WORDS = ("very_slow", "slow", "medium", "fast", "very_fast")
NOT_STYLES = set(GAITS) | {"ff", "loop", "forward", "backward", "left", "right", "r", "l", "bs", "locomotion", "001",
                           "linear", "directional", "very", "slow", "fast", "medium", "the", "over", "obstacle"}
SUFFIXES = (".smart_primitive.json", ".keys.json", ".motion.npz", ".bvh")
# MotionBricks' runtime world is Z up; its SOMA model space (= the contract's) is Y up, facing +Z. The SOMA
# rig's model_to_runtime is a +90 degree turn about X (SpaceConverter MUJOCO). Smart Primitive placements
# are authored in the runtime's world, so they are turned back with this.  # VERIFY against app/runtime/common/rig.py
RUNTIME_FROM_MODEL = synth.qaxis((1.0, 0.0, 0.0), math.pi / 2)


class LibraryNotFound(ChsError):
    status_code = 404
    code = "library_entry_not_found"


# ---------------------------------------------------------------------------- BVH


def _euler_quat(channels: list[str], angles: np.ndarray) -> np.ndarray:
    """BVH rotation channels (degrees, ``(T, k)``) composed in the order listed, like MotionBricks' loader."""
    q = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (angles.shape[0], 1))
    for k, ch in enumerate(channels):
        axis = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[ch[0].upper()]
        q = synth.qmul(q, synth.qaxis(axis, np.radians(angles[:, k])))
    return synth.qnorm(q)


def read_bvh(path: Path) -> dict[str, Any]:
    """A BVH file as ``{names, parents, offsets (J,3) m, local_rot (T,J,4), local_pos (T,J,3) m, fps}``.

    Positions are centimetres (as MotionBricks reads them) unless the file is clearly in metres already;
    namespaces (``actor:Hips``) are dropped; End Sites are skipped."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    head, sep, motion = text.partition("MOTION")
    if not sep:
        raise InputError(f"{Path(path).name} is not a BVH file (no MOTION section)")
    tokens = head.split()
    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    channels: list[list[str]] = []
    stack: list[int] = []
    i = 0
    pending: int | None = None
    in_end = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("ROOT", "JOINT"):
            name = tokens[i + 1].split(":")[-1]
            names.append(name)
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
            pending = len(names) - 1
            i += 2
            continue
        if tok == "End":
            in_end += 1
            pending = None
            i += 2
            continue
        if tok == "{":
            if pending is not None:
                stack.append(pending)
                pending = None
            elif in_end:
                stack.append(-2)  # an End Site's braces
            i += 1
            continue
        if tok == "}":
            if stack:
                top = stack.pop()
                if top == -2:
                    in_end -= 1
            i += 1
            continue
        if tok == "OFFSET":
            if stack and stack[-1] >= 0:
                offsets[stack[-1]] = [float(tokens[i + 1]), float(tokens[i + 2]), float(tokens[i + 3])]
            i += 4
            continue
        if tok == "CHANNELS":
            n = int(tokens[i + 1])
            if stack and stack[-1] >= 0:
                channels[stack[-1]] = tokens[i + 2:i + 2 + n]
            i += 2 + n
            continue
        i += 1
    lines = motion.strip().splitlines()
    frames = int(lines[0].split(":")[1])
    frame_time = float(lines[1].split(":")[1])
    width = sum(len(c) for c in channels)
    data = np.array(" ".join(lines[2:]).split(), dtype=np.float64)
    if frames < 1 or data.size < frames * width:
        raise InputError(f"{Path(path).name}: expected {frames} frames of {width} values")
    data = data[:frames * width].reshape(frames, width)
    off = np.array(offsets, dtype=np.float64)
    j = len(names)
    local_pos = np.broadcast_to(off, (frames, j, 3)).copy()
    local_rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (frames, j, 1))
    col = 0
    for k, chans in enumerate(channels):
        rot_ch = [c for c in chans if c.lower().endswith("rotation")]
        rot_cols = [col + n for n, c in enumerate(chans) if c.lower().endswith("rotation")]
        for n, c in enumerate(chans):
            if c.lower().endswith("position"):
                local_pos[:, k, "XYZ".index(c[0].upper())] = data[:, col + n]
        if rot_ch:
            local_rot[:, k] = _euler_quat(rot_ch, data[:, rot_cols])
        col += len(chans)
    wpos, _ = synth.fk(parents, local_pos[0], local_rot[:1], local_pos[0, 0])
    scale = 0.01 if float(np.ptp(wpos[0, :, 1])) > 3.0 else 1.0
    return {"names": names, "parents": parents, "offsets": off * scale, "local_rot": local_rot,
            "local_pos": local_pos * scale, "fps": round(1.0 / frame_time, 2) if frame_time > 0 else 30.0}


def bvh_to_soma30(bvh: dict[str, Any]) -> dict[str, np.ndarray]:
    """SOMA30 local rotations and root (Hips) positions from a SOMA BVH (30 or 77 joints: extra joints in
    between are folded into their SOMA30 child's rotation)."""
    wpos, wrot = synth.fk(bvh["parents"], bvh["local_pos"], bvh["local_rot"])
    try:
        lpos, lrot = synth.sub_skeleton_locals(bvh["names"], bvh["parents"], wpos, wrot,
                                               formats.SOMA30_JOINTS, formats.SOMA30_PARENTS)
    except ValueError as exc:
        raise InputError(f"not a SOMA skeleton: {exc}") from None
    return {"local_rot": lrot, "root_pos": lpos[:, 0], "fps": float(bvh["fps"])}


def resample_clip(clip: dict[str, np.ndarray], fps: float = synth.FPS) -> dict[str, np.ndarray]:
    src = float(clip["fps"])
    t = clip["root_pos"].shape[0]
    if abs(src - fps) < 1e-3 or t < 2:
        return {**clip, "fps": float(fps)}
    duration = (t - 1) / src
    n = max(1, int(round(duration * fps)) + 1)
    x = np.arange(n) / fps * src
    i0 = np.clip(np.floor(x).astype(int), 0, t - 1)
    i1 = np.clip(i0 + 1, 0, t - 1)
    u = (x - i0)
    rot = synth.qslerp(clip["local_rot"][i0], clip["local_rot"][i1], u[:, None])
    pos = clip["root_pos"][i0] + (clip["root_pos"][i1] - clip["root_pos"][i0]) * u[:, None]
    return {"local_rot": rot, "root_pos": pos, "fps": float(fps)}


def clip_window(clip: dict[str, np.ndarray], frame: int) -> dict[str, np.ndarray]:
    t = clip["root_pos"].shape[0]
    idx = np.clip(np.arange(frame, frame + synth.POSES_PER_TOKEN), 0, t - 1)
    return {"local_rot": clip["local_rot"][idx].astype(np.float64), "root_pos": clip["root_pos"][idx].astype(np.float64)}


# ---------------------------------------------------------------------------- built-in poses


def rest() -> tuple[np.ndarray, np.ndarray]:
    r = formats.default_soma_rest()
    if isinstance(r, tuple):
        pos, rot = r[0], r[1]
    else:  # a Motion or similar
        pos, rot = r.rest_local_pos, r.rest_local_rot
    return np.asarray(pos, dtype=np.float64), np.asarray(rot, dtype=np.float64)


def aim_pose(bones: dict[str, tuple[float, float, float]], lower: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """A pose made by pointing bones (joint -> world direction of its first SOMA30 child) from the rest pose.
    Works whatever the rest pose looks like (T or A), because it aims directions instead of adding angles.
    The root is lowered or raised so the feet stay on the rest pose's ground."""
    names, parents = formats.SOMA30_JOINTS, formats.SOMA30_PARENTS
    rpos, rrot = rest()
    child = {}
    for j, p in enumerate(parents):
        if p >= 0:
            child.setdefault(p, j)
    index = {n: i for i, n in enumerate(names)}
    lrot = rrot.copy()
    wrot = np.zeros_like(rrot)
    for j, p in enumerate(parents):
        wrot[j] = lrot[j] if p < 0 else synth.qmul(wrot[p], lrot[j])
        want = bones.get(names[j])
        if want is not None and j in child:
            cur = synth.qrot(wrot[j], rpos[child[j]])
            wrot[j] = synth.qmul(synth.qbetween(cur, np.asarray(want, dtype=np.float64)), wrot[j])
            lrot[j] = wrot[j] if p < 0 else synth.qmul(synth.qconj(wrot[p]), wrot[j])
    lrot = synth.qnorm(lrot)
    feet = [index[n] for n in formats.CONTACT_JOINTS]
    root = rpos[0].copy()
    if lower:
        rest_w, _ = synth.fk(parents, rpos, rrot)
        posed_w, _ = synth.fk(parents, rpos, lrot)
        root[1] += float(rest_w[feet, 1].min() - posed_w[feet, 1].min())
    return lrot, root


def builtin_poses() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    down = (0.0, -1.0, 0.0)
    foot = (0.0, -0.35, 1.0)
    legs = {"LeftLeg": (0.03, -1.0, 0.0), "RightLeg": (-0.03, -1.0, 0.0), "LeftShin": down, "RightShin": down,
            "LeftFoot": foot, "RightFoot": foot}
    spine = {"Spine1": (0, 1, 0), "Spine2": (0, 1, 0), "Chest": (0, 1, 0), "Neck1": (0, 1, 0.08)}
    return {
        "tpose": aim_pose({**spine, **legs, "LeftArm": (1, 0, 0), "LeftForeArm": (1, 0, 0), "LeftHand": (1, 0, 0),
                           "RightArm": (-1, 0, 0), "RightForeArm": (-1, 0, 0), "RightHand": (-1, 0, 0)}),
        "idle": aim_pose({**spine, **legs, "LeftArm": (0.2, -1, 0.0), "LeftForeArm": (0.12, -1, 0.15), "LeftHand": (0.1, -1, 0.1),
                          "RightArm": (-0.2, -1, 0.0), "RightForeArm": (-0.12, -1, 0.15), "RightHand": (-0.1, -1, 0.1)}),
        "crouch": aim_pose({"Spine1": (0, 1, 0.45), "Spine2": (0, 1, 0.3), "Chest": (0, 1, 0.2), "Neck1": (0, 1, 0.3),
                            "LeftLeg": (0.15, -0.5, 0.85), "RightLeg": (-0.15, -0.5, 0.85),
                            "LeftShin": (0.05, -1.0, -0.35), "RightShin": (-0.05, -1.0, -0.35), "LeftFoot": foot, "RightFoot": foot,
                            "LeftArm": (0.25, -0.7, 0.65), "LeftForeArm": (0.05, -0.3, 1), "RightArm": (-0.25, -0.7, 0.65),
                            "RightForeArm": (-0.05, -0.3, 1)}),
        "arms_up": aim_pose({**spine, **legs, "LeftArm": (0.2, 1, 0), "LeftForeArm": (0.05, 1, 0), "LeftHand": (0, 1, 0),
                             "RightArm": (-0.2, 1, 0), "RightForeArm": (-0.05, 1, 0), "RightHand": (0, 1, 0)}),
    }


BUILTIN_PRIMITIVES = {
    "squat": [{"pose": "crouch", "at": [0.0, 0.0], "facing_deg": 0.0, "hold_s": 0.3},
              {"pose": "idle", "at": [0.0, 0.0], "facing_deg": 0.0, "hold_s": 0.0}],
    "reach_up": [{"pose": "arms_up", "at": [0.0, 0.0], "facing_deg": 0.0, "hold_s": 0.4},
                 {"pose": "idle", "at": [0.0, 0.0], "facing_deg": 0.0, "hold_s": 0.0}],
}


# ---------------------------------------------------------------------------- tags from names


def tags_from_name(stem: str, folder: str = "") -> dict[str, Any]:
    words = [w for w in re.split(r"[^a-z0-9]+", f"{folder} {stem}".lower()) if w]
    gait = next((g for g in GAITS if g in words), None)
    text = "_".join(words)
    speed = next((s for s in sorted(SPEED_WORDS, key=len, reverse=True) if f"_{s}_" in f"_{text}_"), None)
    style = next((w for w in re.split(r"[^a-z0-9]+", stem.lower()) if w and w.isalpha() and w not in NOT_STYLES
                  and len(w) > 2), None)
    return {"gait": gait, "style": style, "speed": speed}


def placement_matrix(t: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    lt = t.get("local_transform") or {}
    tr = np.asarray(lt.get("translation") or (0.0, 0.0, 0.0), dtype=np.float64)
    rot = synth.qnorm(np.asarray(lt.get("rotation_xyzw") or (0.0, 0.0, 0.0, 1.0), dtype=np.float64))
    return rot, tr


# ---------------------------------------------------------------------------- the library


class PoseLibrary:
    def __init__(self, library_dir: Path, *, repo_dir: Path | None = None, allow_samples: bool = False) -> None:
        self.dir = Path(library_dir)
        self.repo_dir = Path(repo_dir) if repo_dir else None
        self.allow_samples = allow_samples
        self.entries: dict[str, dict[str, Any]] = {}
        self._builtins = None
        self._clips: OrderedDict[tuple[str, float], dict[str, np.ndarray]] = OrderedDict()
        self._lock = threading.RLock()
        self._signature: tuple | None = None
        self.scanned_at: float | None = None

    # -- scanning -----------------------------------------------------------

    def sample_dirs(self) -> list[Path]:
        if not (self.allow_samples and self.repo_dir):
            return []
        assets = self.repo_dir / "assets"
        return [d for d in (assets / "motions" / "soma", assets / "smart_primitives" / "soma") if d.is_dir()]

    def _files(self) -> list[tuple[Path, str]]:
        found: list[tuple[Path, str]] = []
        if self.dir.is_dir():
            for path in sorted(self.dir.rglob("*")):
                if path.is_file() and path.name != "index.json" and path.name.lower().endswith(SUFFIXES):
                    found.append((path, "library"))
        for d in self.sample_dirs():
            for path in sorted(d.rglob("*")):
                if path.is_file() and path.name.lower().endswith((".bvh", ".smart_primitive.json")):
                    found.append((path, "sample"))
        return found

    def builtins(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        if self._builtins is None:
            self._builtins = builtin_poses()
        return self._builtins

    def scan(self, force: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            files = self._files()
            sig = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p, _ in files) + (self.allow_samples,)
            if not force and sig == self._signature:
                return list(self.entries.values())
            old = self._read_index()
            entries: dict[str, dict[str, Any]] = {}
            for name, (rot, root) in self.builtins().items():
                entries[name] = {"name": name, "kind": "pose", "source": "builtin", "gait": "idle" if name == "idle" else None,
                                 "style": None, "speed": None, "speed_mps": 0.0, "frames": 1, "fps": synth.FPS,
                                 "evaluation_only": False}
            for name, keys in BUILTIN_PRIMITIVES.items():
                entries[name] = {"name": name, "kind": "primitive", "source": "builtin", "keys": len(keys),
                                 "evaluation_only": False, "gait": None, "style": None, "speed": None}
            for path, source in files:
                key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
                cached = old.get(str(path))
                if cached and tuple(cached.get("_key") or ()) == key:
                    entry = dict(cached)
                else:
                    try:
                        entry = self._index_file(path, source)
                    except Exception as exc:  # noqa: BLE001
                        log.warning("skipping %s: %s", path, exc)
                        continue
                    entry["_key"] = list(key)
                name = entry["name"]
                if name in entries:  # the same name twice: keep the first, suffix the rest
                    if entries[name].get("source") == "builtin" and source == "library":
                        log.warning("%s: %r is a built-in name; listed as %s_1", path, name, name)
                    n = 1
                    while f"{name}_{n}" in entries:
                        n += 1
                    name = entry["name"] = f"{name}_{n}"
                entries[name] = entry
            self.entries = entries
            self._signature = sig
            self.scanned_at = time.time()
            self._write_index()
            return list(entries.values())

    def _index_file(self, path: Path, source: str) -> dict[str, Any]:
        lower = path.name.lower()
        suffix = next(s for s in SUFFIXES if lower.endswith(s))
        stem = path.name[: -len(suffix)]
        folder = path.parent.name
        entry: dict[str, Any] = {"name": stem, "file": str(path), "source": source,
                                 "evaluation_only": source == "sample", **tags_from_name(stem, folder)}
        meta_path = path.with_name(path.name + ".tags.json")
        if suffix == ".bvh":
            clip = resample_clip(bvh_to_soma30(read_bvh(path)))
            self._remember_clip(str(path), clip)
            frames = clip["root_pos"].shape[0]
            dur = (frames - 1) / synth.FPS
            travel = float(np.linalg.norm((clip["root_pos"][-1] - clip["root_pos"][0])[[0, 2]]))
            entry.update({"kind": "clip", "frames": frames, "fps": synth.FPS, "duration_s": round(dur, 3),
                          "speed_mps": round(travel / dur, 3) if dur > 0 else 0.0})
        elif suffix == ".motion.npz":
            m = formats.load_motion(path)
            frames = int(m.local_rot.shape[0])
            dur = (frames - 1) / float(m.fps)
            travel = float(np.linalg.norm((m.root_pos[-1] - m.root_pos[0])[[0, 2]])) if frames > 1 else 0.0
            entry.update({"kind": "pose" if frames <= synth.POSES_PER_TOKEN else "clip", "frames": frames,
                          "fps": float(m.fps), "duration_s": round(dur, 3), "speed_mps": round(travel / dur, 3) if dur > 0 else 0.0})
            if m.meta.get("evaluation_only"):
                entry["evaluation_only"] = True
        elif suffix == ".keys.json":
            pk = formats.load_posekeys(path)
            entry.update({"kind": "primitive", "keys": len(pk.keys)})
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("rig") not in (None, "soma"):
                raise InputError(f"a {data.get('rig')} primitive, not SOMA")
            entry.update({"kind": "primitive", "name": data.get("name") or stem,
                          "sequences": [s.get("name") for s in data.get("sequences") or []]})
        if meta_path.exists():
            try:
                entry.update({k: v for k, v in json.loads(meta_path.read_text(encoding="utf-8")).items()
                              if k in ("gait", "style", "speed", "tags", "frame", "about")})
            except ValueError:
                pass
        return entry

    def _read_index(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads((self.dir / "index.json").read_text(encoding="utf-8"))
            if data.get("version") != INDEX_VERSION:
                return {}
            return {e["file"]: e for e in data.get("entries", []) if e.get("file")}
        except (OSError, ValueError, AttributeError):
            return {}

    def _write_index(self) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.dir / "index.json.tmp"
            tmp.write_text(json.dumps({"version": INDEX_VERSION, "updated_at": time.time(),
                                       "entries": list(self.entries.values())}, indent=1), encoding="utf-8")
            os.replace(tmp, self.dir / "index.json")
        except OSError as exc:
            log.warning("could not write the library index: %s", exc)

    # -- reading ------------------------------------------------------------

    def list(self, *, kind: str | None = None, gait: str | None = None, style: str | None = None,
             q: str | None = None) -> list[dict[str, Any]]:
        out = []
        for e in self.scan():
            if kind and e.get("kind") != kind or gait and e.get("gait") != gait or style and e.get("style") != style:
                continue
            if q and q.lower() not in e["name"].lower():
                continue
            out.append({k: v for k, v in e.items() if not k.startswith("_") and k != "file"})
        return out

    def get(self, name: str) -> dict[str, Any]:
        self.scan()
        entry = self.entries.get(name)
        if entry is None:
            raise LibraryNotFound(f"no library entry {name!r}" + ("" if self.allow_samples else
                                  " (MotionBricks' sample motions are off: CHS_MOTIONBRICKS_ALLOW_SAMPLES)"))
        return entry

    def _remember_clip(self, key: str, clip: dict[str, np.ndarray]) -> None:
        self._clips[key] = clip
        self._clips.move_to_end(key)
        while len(self._clips) > 24:
            self._clips.popitem(last=False)

    def clip(self, name: str) -> dict[str, np.ndarray]:
        """A pose or clip entry as SOMA30 frames at 30 Hz: ``{local_rot (T,30,4), root_pos (T,3), fps}``."""
        entry = self.get(name)
        if entry.get("source") == "builtin":
            if entry["kind"] != "pose":
                raise InputError(f"{name!r} is a primitive, not a pose")
            rot, root = self.builtins()[name]
            return {"local_rot": rot[None], "root_pos": root[None], "fps": float(synth.FPS)}
        return self.clip_file(Path(entry["file"]))

    def clip_file(self, path: Path) -> dict[str, np.ndarray]:
        key = str(path)
        with self._lock:
            if key in self._clips:
                self._clips.move_to_end(key)
                return self._clips[key]
        lower = path.name.lower()
        if lower.endswith(".bvh"):
            clip = resample_clip(bvh_to_soma30(read_bvh(path)))
        elif lower.endswith(".npz"):
            m = formats.load_motion(path)
            if tuple(m.joint_names) != tuple(formats.SOMA30_JOINTS):
                raise InputError(f"{path.name} is not a SOMA30 motion")
            clip = resample_clip({"local_rot": np.asarray(m.local_rot, np.float64), "root_pos": np.asarray(m.root_pos, np.float64),
                                  "fps": float(m.fps)})
        else:
            raise InputError(f"{path.name} is not a pose or clip")
        with self._lock:
            self._remember_clip(key, clip)
        return clip

    def window(self, name: str, frame: int | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        entry = self.get(name)
        if entry.get("kind") == "primitive":
            raise InputError(f"{name!r} is a primitive; use it in primitives, not as a pose")
        clip = self.clip(name)
        frames = clip["root_pos"].shape[0]
        f = int(entry.get("frame") or 0) if frame is None else int(frame)
        if not 0 <= f < frames:
            raise InputError(f"{name!r} has {frames} frame(s); frame {f} is out of range")
        if frames == 1:
            w = synth.still_window(clip["local_rot"][0], clip["root_pos"][0])
            still = True
        else:
            w = clip_window(clip, f)
            still = False
        return w, {"name": name, "evaluation_only": bool(entry.get("evaluation_only")), "still": still,
                   "gait": entry.get("gait"), "style": entry.get("style"), "speed_mps": entry.get("speed_mps")}

    def gait_entry(self, speed: float, style: str | None = None) -> dict[str, Any] | None:
        """The clip whose measured speed is closest to ``speed`` (preferring ``style``), for locomotion targets."""
        clips = [e for e in self.scan() if e.get("kind") == "clip" and e.get("gait") in ("walk", "jog", "run", "sprint", "crouch")]
        if style:
            styled = [e for e in clips if e.get("style") == style or e.get("gait") == style]
            clips = styled or clips
        if not clips:
            return None
        return min(clips, key=lambda e: abs(float(e.get("speed_mps") or 0) - speed))

    # -- primitives -----------------------------------------------------------

    def primitive(self, name: str, variation: int | str | None = None) -> list[dict[str, Any]]:
        """A primitive as key targets relative to its own placement (origin, facing +Z):
        ``[{window, info, hold_frames, params}]`` plus ``{"key": {...}}`` for keys-file primitives whose poses
        still need resolving."""
        entry = self.get(name)
        if entry.get("kind") != "primitive":
            raise InputError(f"{name!r} is a {entry.get('kind')}, not a primitive")
        if entry.get("source") == "builtin":
            return [{"key": {"pose": {"library": k["pose"]}, "at": k["at"], "facing_deg": k["facing_deg"],
                             "hold_s": k["hold_s"]}} for k in BUILTIN_PRIMITIVES[name]]
        path = Path(entry["file"])
        if path.name.lower().endswith(".keys.json"):
            pk = formats.load_posekeys(path)
            return [{"key": {"pose": k.pose, "at": list(k.at), "facing_deg": k.facing_deg, "hold_s": k.hold_s or 0.0}}
                    for k in pk.keys]
        return self._smart_primitive(path, variation, bool(entry.get("evaluation_only")))

    def _smart_primitive(self, path: Path, variation: int | str | None, evaluation_only: bool) -> list[dict[str, Any]]:
        """Read a MotionBricks Smart Primitive: the chosen sequence's target poses (clip + time), each placed by
        its node's transform (composed from the root down) and turned from the runtime's Z-up world into the
        contract's space.  # VERIFY against app/runtime/common/io/smart_primitive_document.py: whether the
        clip's own root offset is kept (assumed: yes, like clip.sample(root_offset=placement*model_to_runtime))
        and whether a sequence's nodes are nested (assumed: transforms compose down the tree)."""
        data = json.loads(path.read_text(encoding="utf-8"))
        nodes: dict[int, dict[str, Any]] = {}

        def walk(node: dict[str, Any], rot: np.ndarray, tr: np.ndarray) -> None:
            r, t = placement_matrix(node)
            wrot = synth.qmul(rot, r)
            wtr = tr + synth.qrot(rot, t)
            nodes[int(node.get("id", -1))] = {"node": node, "rot": wrot, "tr": wtr}
            for c in node.get("children") or []:
                walk(c, wrot, wtr)

        walk(data.get("root") or {}, np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3))
        sequences = data.get("sequences") or []
        if not sequences:
            raise InputError(f"{path.name} has no sequences")
        if isinstance(variation, str) and not variation.isdigit():
            seq = next((s for s in sequences if s.get("name") == variation), None)
            if seq is None:
                raise InputError(f"{path.name} has no sequence {variation!r}; it has {[s.get('name') for s in sequences]}")
        else:
            v = int(variation or 0)
            if not 0 <= v < len(sequences):
                raise InputError(f"{path.name} has {len(sequences)} sequence(s)")
            seq = sequences[v]
        inv = synth.qconj(RUNTIME_FROM_MODEL)
        out = []
        for node_id in seq.get("node_ids") or []:
            n = nodes.get(int(node_id))
            if n is None:
                continue
            comp = next((c for c in n["node"].get("components") or [] if c.get("type") == "target_pose"), None)
            if comp is None:
                continue
            clip_path = (path.parent / comp["clip"]).resolve()
            clip = self.clip_file(clip_path)
            if comp.get("playback_mode") == "frames" and comp.get("frame_index") is not None:
                frame = int(round(int(comp["frame_index"]) * synth.FPS / 30.0))
            else:
                frame = int(round(float(comp.get("sample_time_seconds") or 0.0) * synth.FPS))
            window = clip_window(clip, max(0, min(frame, clip["root_pos"].shape[0] - 1)))
            # placement in the contract's space: inv(M) * P * M
            rot = synth.qmul(inv, synth.qmul(n["rot"], RUNTIME_FROM_MODEL))
            tr = synth.qrot(inv, n["tr"])
            window = synth.transform_window(window, rot, tr)
            lo, hi = int(comp.get("min_tokens") or 8), int(comp.get("max_tokens") or 14)
            out.append({"window": window, "info": {"name": f"{path.stem}:{n['node'].get('name')}",
                                                   "evaluation_only": evaluation_only, "still": False},
                        "hold_frames": 0,
                        "params": {"num_poses": int(comp.get("num_poses_to_use") or 4),
                                   "transition_early_by_frames": int(comp.get("transition_early_by_frames") or 0),
                                   "tokens": list(synth.token_range(min(lo, hi), max(lo, hi))),
                                   "ik_pins": int(comp.get("ik_pin_mask") or 0)}})
        if not out:
            raise InputError(f"{path.name}: sequence {seq.get('name')!r} has no target poses")
        return out

    # -- saving -------------------------------------------------------------

    def save(self, name: str, src: Path, *, frame: int | None = None, t: float | None = None,
             tags: dict[str, Any] | None = None, overwrite: bool = False) -> dict[str, Any]:
        """Add a pose, clip (from a core-motion file) or key list (from a core-posekeys file) to the library."""
        if not NAME_RE.match(name or ""):
            raise InputError("name: 1-80 letters, digits, '_', '-' or '.', starting with a letter or digit")
        self.scan()
        existing = self.entries.get(name)
        if existing is not None and (existing.get("source") != "library" or not overwrite):
            raise InputError(f"{name!r} already exists" + ("" if existing.get("source") != "library" else "; pass overwrite"))
        self.dir.mkdir(parents=True, exist_ok=True)
        head = src.read_bytes()[:2]
        if head == b"PK":  # an .npz (zip)
            m = formats.load_motion(src)
            formats.validate_motion(m)
            if tuple(m.joint_names) != tuple(formats.SOMA30_JOINTS):
                raise InputError("only SOMA30 motions can go in the library")
            if frame is not None or t is not None:
                f = int(frame if frame is not None else round(float(t) * float(m.fps)))
                if not 0 <= f < m.local_rot.shape[0]:
                    raise InputError(f"the motion has {m.local_rot.shape[0]} frames; frame {f} is out of range")
                m = formats.Motion(fps=m.fps, joint_names=m.joint_names, parents=m.parents, rest_local_pos=m.rest_local_pos,
                                   rest_local_rot=m.rest_local_rot, local_rot=m.local_rot[f:f + 1], root_pos=m.root_pos[f:f + 1],
                                   foot_contacts=m.foot_contacts[f:f + 1], segments=np.array([[0, 1]], dtype=np.int64),
                                   meta={**(m.meta or {}), "library_frame": f})
            dest = self.dir / f"{name}.motion.npz"
            formats.save_motion(dest, m)
        else:
            try:
                data = json.loads(src.read_text(encoding="utf-8"))
            except (ValueError, UnicodeDecodeError):
                raise InputError("source must be a core-motion .npz or a core-posekeys .json") from None
            if data.get("format") == "core-posekeys":
                formats.load_posekeys(src)
                dest = self.dir / f"{name}.keys.json"
                shutil.copyfile(src, dest)
            elif data.get("format") == "motionbricks.smart_primitive.authoring":
                dest = self.dir / f"{name}.smart_primitive.json"
                data["name"] = name
                dest.write_text(json.dumps(data, indent=1), encoding="utf-8")
            else:
                raise InputError("source must be a core-motion .npz or a core-posekeys .json")
        if tags:
            dest.with_name(dest.name + ".tags.json").write_text(json.dumps(
                {k: v for k, v in tags.items() if k in ("gait", "style", "speed", "tags", "frame", "about") and v is not None}),
                encoding="utf-8")
        self.scan(force=True)
        entry = next((e for e in self.entries.values() if e.get("file") == str(dest)), None)
        if entry is None:
            raise InputError(f"saved {dest.name}, but it could not be read back")
        return {k: v for k, v in entry.items() if not k.startswith("_") and k != "file"}
