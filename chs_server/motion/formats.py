"""The motion pipeline's file formats, the SOMA skeleton and vectorised quaternion maths.

Every service that makes, edits or plays motion speaks these formats, so files can move between
services as ``core://`` URIs without conversion. Only numpy and the standard library are used:
worker processes in other environments can import this file too.

Conventions (all formats)
-------------------------
* metres, +Y up, the character faces +Z (so its left is +X, as in glTF);
* quaternions are ``(x, y, z, w)`` and stored as float32;
* a skeleton is listed parents-first: ``parents[0] == -1`` (the root) and ``parents[j] < j``.

Formats
-------
**core-motion v1** (``.npz``): a skeleton with its rest pose plus per-frame local joint rotations,
root positions and foot contacts. See :class:`Motion`, :func:`save_motion`, :func:`load_motion`.

**core-posekeys v1** (JSON): key poses placed on the ground plane, for "pose here, walk there"::

    {"format": "core-posekeys", "version": 1, "skeleton": "soma30",
     "keys": [{"pose": {"library": "idle"}, "at": [0, 0], "facing_deg": 0},
              {"pose": {"motion": "core://kimodo/jobs/ab12/motion.npz", "t": 1.5},
               "at": [2, 1], "facing_deg": 90, "hold_s": 0.5, "t": 3.0},
              {"pose": {"inline": "<base64 float32 (30, 4) local quaternions>"}, "at": [3, 3], "facing_deg": 180}]}

**core-bonemap v1** (JSON): which bones of a rigged GLB play which SOMA joints. See :class:`BoneMap`.
"""

from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterable

import numpy as np

# ---------------------------------------------------------------------------- the SOMA skeleton

SOMA30_JOINTS: tuple[str, ...] = (
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd",
    "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase",
)

_SOMA30_PARENT_NAMES = {
    "Hips": None, "Spine1": "Hips", "Spine2": "Spine1", "Chest": "Spine2", "Neck1": "Chest", "Neck2": "Neck1",
    "Head": "Neck2", "Jaw": "Head", "LeftEye": "Head", "RightEye": "Head",
    "LeftShoulder": "Chest", "LeftArm": "LeftShoulder", "LeftForeArm": "LeftArm", "LeftHand": "LeftForeArm",
    "LeftHandThumbEnd": "LeftHand", "LeftHandMiddleEnd": "LeftHand",
    "RightShoulder": "Chest", "RightArm": "RightShoulder", "RightForeArm": "RightArm", "RightHand": "RightForeArm",
    "RightHandThumbEnd": "RightHand", "RightHandMiddleEnd": "RightHand",
    "LeftLeg": "Hips", "LeftShin": "LeftLeg", "LeftFoot": "LeftShin", "LeftToeBase": "LeftFoot",
    "RightLeg": "Hips", "RightShin": "RightLeg", "RightFoot": "RightShin", "RightToeBase": "RightFoot",
}
SOMA30_PARENTS: tuple[int, ...] = tuple(
    -1 if _SOMA30_PARENT_NAMES[n] is None else SOMA30_JOINTS.index(_SOMA30_PARENT_NAMES[n]) for n in SOMA30_JOINTS)
SOMA30_INDEX: dict[str, int] = {n: i for i, n in enumerate(SOMA30_JOINTS)}

# Joints whose ground contact ``Motion.foot_contacts`` reports, in its column order.
CONTACT_JOINTS: tuple[str, ...] = ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")

MOTION_FORMAT, POSEKEYS_FORMAT, BONEMAP_FORMAT = "core-motion", "core-posekeys", "core-bonemap"
QUAT_TOLERANCE = 1e-3  # how far from unit length a stored quaternion may be


class FormatError(ValueError):
    """A motion, pose-key or bone-map file (or object) doesn't follow its format."""


# ---------------------------------------------------------------------------- quaternions (x, y, z, w)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.where(n < 1e-12, 1.0, n)


def quat_conj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q)
    return np.concatenate([-q[..., :3], q[..., 3:]], axis=-1)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b`` (apply ``b`` first, then ``a``); broadcasts over leading axes."""
    a, b = np.asarray(a), np.asarray(b)
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors ``v (..., 3)`` by unit quaternions ``q (..., 4)``."""
    q, v = np.asarray(q), np.asarray(v)
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Spherical interpolation from ``a`` (t=0) to ``b`` (t=1) along the shorter arc.

    ``t`` is a number or an array lined up with the *leading* axes of ``a`` (e.g. ``(T,)`` for
    ``(T, J, 4)`` quaternions); trailing axes are added as needed.
    """
    a, b = quat_normalize(a), quat_normalize(b)
    t = np.asarray(t, dtype=np.float64)
    if t.ndim < a.ndim:
        t = t.reshape(t.shape + (1,) * (a.ndim - t.ndim))
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.abs(dot)
    near = dot > 0.9995
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin = np.sin(theta)
    safe = np.where(near, 1.0, sin)
    wa = np.where(near, 1.0 - t, np.sin((1.0 - t) * theta) / safe)
    wb = np.where(near, t, np.sin(t * theta) / safe)
    return quat_normalize(wa * a + wb * b)


def quat_from_axis_angle(axis: np.ndarray, angle: np.ndarray | float) -> np.ndarray:
    """Quaternions from rotation axes ``(..., 3)`` and angles in radians ``(...)``."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-12)
    half = np.asarray(angle, dtype=np.float64)[..., None] / 2.0
    axis, half = np.broadcast_arrays(axis, half)
    return np.concatenate([axis * np.sin(half), np.cos(half[..., :1])], axis=-1)


def quat_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The shortest rotation taking direction ``u`` to direction ``v`` (both ``(..., 3)``)."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    u, v = np.broadcast_arrays(u, v)
    dot = np.sum(u * v, axis=-1, keepdims=True)
    q = np.concatenate([np.cross(u, v), 1.0 + dot], axis=-1)
    # Opposite directions: turn half a circle about any axis perpendicular to u.
    opposite = (dot < -1.0 + 1e-8)[..., 0]
    if np.any(opposite):
        uo = u[opposite]
        axis = np.cross(uo, np.array([1.0, 0.0, 0.0]))
        weak = np.linalg.norm(axis, axis=-1) < 1e-6
        axis[weak] = np.cross(uo[weak], np.array([0.0, 1.0, 0.0]))
        q[opposite] = np.concatenate([axis / np.linalg.norm(axis, axis=-1, keepdims=True),
                                      np.zeros(axis.shape[:-1] + (1,))], axis=-1)
    return quat_normalize(q)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrices ``(..., 3, 3)`` from unit quaternions ``(..., 4)``."""
    x, y, z, w = np.moveaxis(quat_normalize(q), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def quat_from_matrix(m: np.ndarray) -> np.ndarray:
    """Unit quaternions ``(..., 4)`` (w >= 0) from rotation matrices ``(..., 3, 3)``."""
    m = np.asarray(m, dtype=np.float64)
    m00, m11, m22 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    trace = m00 + m11 + m22
    # Four candidate formulas; use the numerically largest component for each matrix (Shepperd).
    cands = np.stack([
        np.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1], 1 + trace], -1),
        np.stack([1 + m00 - m11 - m22, m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] - m[..., 1, 2]], -1),
        np.stack([m[..., 0, 1] + m[..., 1, 0], 1 - m00 + m11 - m22, m[..., 1, 2] + m[..., 2, 1], m[..., 0, 2] - m[..., 2, 0]], -1),
        np.stack([m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], 1 - m00 - m11 + m22, m[..., 1, 0] - m[..., 0, 1]], -1),
    ], axis=-2)
    choice = np.argmax(np.stack([trace, m00, m11, m22], axis=-1), axis=-1)
    q = np.take_along_axis(cands, choice[..., None, None], axis=-2)[..., 0, :]
    q = quat_normalize(q)
    return np.where(q[..., 3:] < 0, -q, q)


def _identity_quats(*shape: int) -> np.ndarray:
    q = np.zeros(shape + (4,), dtype=np.float32)
    q[..., 3] = 1.0
    return q


# ---------------------------------------------------------------------------- core-motion v1


@dataclass
class Motion:
    """A skeleton, its rest pose and an animation of it.

    ``local_rot[t, j]`` is joint ``j``'s rotation relative to its parent (the same space as
    ``rest_local_rot``: a frame equal to the rest rotations *is* the rest pose). Forward kinematics,
    as in BVH: ``world_rot[j] = world_rot[parent] * local_rot[j]`` and
    ``world_pos[j] = world_pos[parent] + world_rot[parent] · rest_local_pos[j]``; the root takes
    ``root_pos[t]`` and ``local_rot[t, 0]`` as its world position and rotation.

    Fields: ``rest_local_pos (J, 3)`` offsets from each parent (the root's is its rest position),
    ``rest_local_rot (J, 4)``, ``local_rot (T, J, 4)``, ``root_pos (T, 3)``, ``foot_contacts (T, 4)``
    in 0..1 for :data:`CONTACT_JOINTS`, ``segments (S, 2)`` ``[start, end)`` frame ranges of the
    pieces it was generated from, and ``meta`` (anything JSON-serialisable: source, prompt, seed...).
    Missing ``foot_contacts`` / ``segments`` / ``meta`` default to zeros / one segment / ``{}``.
    """

    fps: float
    joint_names: list[str]
    parents: np.ndarray
    rest_local_pos: np.ndarray
    rest_local_rot: np.ndarray
    local_rot: np.ndarray
    root_pos: np.ndarray
    foot_contacts: np.ndarray | None = None
    segments: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.fps = float(self.fps)
        self.joint_names = [str(n) for n in self.joint_names]
        self.parents = np.asarray(self.parents, dtype=np.int32)
        self.rest_local_pos = np.asarray(self.rest_local_pos, dtype=np.float32)
        self.rest_local_rot = np.asarray(self.rest_local_rot, dtype=np.float32)
        self.local_rot = np.asarray(self.local_rot, dtype=np.float32)
        self.root_pos = np.asarray(self.root_pos, dtype=np.float32)
        t = self.local_rot.shape[0] if self.local_rot.ndim == 3 else 0
        if self.foot_contacts is None:
            self.foot_contacts = np.zeros((t, len(CONTACT_JOINTS)), dtype=np.float32)
        self.foot_contacts = np.asarray(self.foot_contacts, dtype=np.float32)
        if self.segments is None:
            self.segments = np.array([[0, t]], dtype=np.int32)
        self.segments = np.asarray(self.segments, dtype=np.int32).reshape(-1, 2)
        self.meta = dict(self.meta or {})

    @property
    def num_frames(self) -> int:
        return int(self.local_rot.shape[0])

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def duration_s(self) -> float:
        return (self.num_frames - 1) / self.fps if self.num_frames else 0.0

    def copy(self) -> "Motion":
        return copy.deepcopy(self)


def _check_quats(name: str, q: np.ndarray) -> None:
    if not np.all(np.isfinite(q)):
        raise FormatError(f"{name} has NaN or infinite values")
    bad = np.abs(np.linalg.norm(q.astype(np.float64), axis=-1) - 1.0) > QUAT_TOLERANCE
    if np.any(bad):
        raise FormatError(f"{name} has {int(bad.sum())} quaternions that aren't unit length")


def validate_parents(parents: np.ndarray, joints: int) -> None:
    p = np.asarray(parents)
    if p.shape != (joints,):
        raise FormatError(f"parents must have shape ({joints},), not {p.shape}")
    if joints and p[0] != -1:
        raise FormatError("the first joint must be the root (parent -1)")
    for j in range(1, joints):
        if not 0 <= p[j] < j:
            raise FormatError(f"joint {j}'s parent must be an earlier joint, not {int(p[j])}")


def validate_motion(m: Motion) -> None:
    """Raise :class:`FormatError` unless ``m`` is a well-formed motion."""
    if not isinstance(m, Motion):
        raise FormatError(f"expected a Motion, not {type(m).__name__}")
    if not (math.isfinite(m.fps) and m.fps > 0):
        raise FormatError(f"fps must be a positive number, not {m.fps}")
    j = len(m.joint_names)
    if j == 0:
        raise FormatError("a motion needs at least one joint")
    if len(set(m.joint_names)) != j:
        raise FormatError("joint names must be unique")
    validate_parents(m.parents, j)
    t = m.num_frames
    shapes = {"rest_local_pos": (m.rest_local_pos, (j, 3)), "rest_local_rot": (m.rest_local_rot, (j, 4)),
              "local_rot": (m.local_rot, (t, j, 4)), "root_pos": (m.root_pos, (t, 3)),
              "foot_contacts": (m.foot_contacts, (t, len(CONTACT_JOINTS)))}
    for name, (arr, shape) in shapes.items():
        if arr.shape != shape:
            raise FormatError(f"{name} must have shape {shape}, not {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise FormatError(f"{name} has NaN or infinite values")
    if m.local_rot.ndim != 3 or t < 1:
        raise FormatError("a motion needs at least one frame")
    _check_quats("rest_local_rot", m.rest_local_rot)
    _check_quats("local_rot", m.local_rot)
    if np.any(m.foot_contacts < -1e-6) or np.any(m.foot_contacts > 1 + 1e-6):
        raise FormatError("foot_contacts must be between 0 and 1")
    seg = m.segments
    if seg.ndim != 2 or seg.shape[1] != 2:
        raise FormatError(f"segments must have shape (S, 2), not {seg.shape}")
    if np.any(seg[:, 0] < 0) or np.any(seg[:, 1] > t) or np.any(seg[:, 0] >= seg[:, 1]):
        raise FormatError(f"segments must be non-empty [start, end) ranges within 0..{t}")
    try:
        json.dumps(m.meta)
    except (TypeError, ValueError) as exc:
        raise FormatError(f"meta must be JSON-serialisable: {exc}") from None


def save_motion(path: str | Path | BinaryIO, m: Motion) -> None:
    """Write ``m`` as a core-motion v1 ``.npz`` (validated first). ``path`` may be a binary file object."""
    validate_motion(m)
    arrays = {
        "format": np.array(MOTION_FORMAT), "version": np.array(1, dtype=np.int32),
        "fps": np.array(m.fps, dtype=np.float64), "joint_names": np.array(m.joint_names, dtype=np.str_),
        "parents": m.parents.astype(np.int32), "rest_local_pos": m.rest_local_pos.astype(np.float32),
        "rest_local_rot": m.rest_local_rot.astype(np.float32), "local_rot": m.local_rot.astype(np.float32),
        "root_pos": m.root_pos.astype(np.float32), "foot_contacts": m.foot_contacts.astype(np.float32),
        "segments": m.segments.astype(np.int32), "meta": np.array(json.dumps(m.meta)),
    }
    if hasattr(path, "write"):
        np.savez_compressed(path, **arrays)
        return
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:  # a file object, so numpy doesn't append ".npz" to the name
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def motion_bytes(m: Motion) -> bytes:
    """``m`` as the bytes of a core-motion file."""
    buf = io.BytesIO()
    save_motion(buf, m)
    return buf.getvalue()


def load_motion(path: str | Path | BinaryIO | bytes) -> Motion:
    """Read and validate a core-motion v1 file (a path, a binary file object or the file's bytes)."""
    source = io.BytesIO(path) if isinstance(path, (bytes, bytearray)) else path
    try:
        with np.load(source, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    except FileNotFoundError:
        raise
    except Exception as exc:  # noqa: BLE001 - zip, pickle and npy errors all mean "not a motion file"
        raise FormatError(f"not a core-motion file: {type(exc).__name__}: {exc}") from None
    missing = [k for k in ("format", "version", "fps", "joint_names", "parents", "rest_local_pos", "rest_local_rot",
                           "local_rot", "root_pos") if k not in data]
    if missing:
        raise FormatError(f"not a core-motion file: missing {', '.join(missing)}")
    if str(data["format"]) != MOTION_FORMAT:
        raise FormatError(f"format is {str(data['format'])!r}, not {MOTION_FORMAT!r}")
    if int(data["version"]) != 1:
        raise FormatError(f"core-motion version {int(data['version'])} isn't supported (this reads version 1)")
    for name in ("local_rot", "rest_local_rot"):
        if data[name].dtype != np.float32:
            raise FormatError(f"{name} must be float32, not {data[name].dtype}")
    for name in ("rest_local_pos", "root_pos", "foot_contacts", "fps"):
        if name in data and not np.issubdtype(data[name].dtype, np.floating):
            raise FormatError(f"{name} must be floating point, not {data[name].dtype}")
    for name in ("parents", "segments"):
        if name in data and not np.issubdtype(data[name].dtype, np.integer):
            raise FormatError(f"{name} must be integers, not {data[name].dtype}")
    if data["joint_names"].dtype.kind != "U":
        raise FormatError("joint_names must be strings")
    try:
        meta = json.loads(str(data["meta"])) if "meta" in data else {}
    except ValueError as exc:
        raise FormatError(f"meta isn't JSON: {exc}") from None
    if not isinstance(meta, dict):
        raise FormatError("meta must be a JSON object")
    m = Motion(fps=float(data["fps"]), joint_names=[str(n) for n in data["joint_names"].reshape(-1)],
               parents=data["parents"], rest_local_pos=data["rest_local_pos"], rest_local_rot=data["rest_local_rot"],
               local_rot=data["local_rot"], root_pos=data["root_pos"], foot_contacts=data.get("foot_contacts"),
               segments=data.get("segments"), meta=meta)
    validate_motion(m)
    return m


def fk_world(m: Motion) -> tuple[np.ndarray, np.ndarray]:
    """World joint positions ``(T, J, 3)`` and rotations ``(T, J, 4)``, float32."""
    t, j = m.num_frames, m.num_joints
    pos = np.zeros((t, j, 3), dtype=np.float64)
    rot = np.zeros((t, j, 4), dtype=np.float64)
    local = m.local_rot.astype(np.float64)
    offsets = m.rest_local_pos.astype(np.float64)
    pos[:, 0] = m.root_pos
    rot[:, 0] = local[:, 0]
    for k in range(1, j):
        p = int(m.parents[k])
        rot[:, k] = quat_mul(rot[:, p], local[:, k])
        pos[:, k] = pos[:, p] + quat_rotate(rot[:, p], np.broadcast_to(offsets[k], (t, 3)))
    return pos.astype(np.float32), quat_normalize(rot).astype(np.float32)


def rest_world(rest_local_pos: np.ndarray, rest_local_rot: np.ndarray,
               parents: Iterable[int] = SOMA30_PARENTS) -> tuple[np.ndarray, np.ndarray]:
    """World positions ``(J, 3)`` and rotations ``(J, 4)`` of a rest pose."""
    parents = list(parents)
    m = Motion(fps=1.0, joint_names=[str(i) for i in range(len(parents))], parents=parents,
               rest_local_pos=rest_local_pos, rest_local_rot=rest_local_rot,
               local_rot=np.asarray(rest_local_rot)[None], root_pos=np.asarray(rest_local_pos)[:1])
    pos, rot = fk_world(m)
    return pos[0], rot[0]


def default_soma_rest() -> tuple[np.ndarray, np.ndarray]:
    """An approximate 1.75 m SOMA T-pose: ``(rest_local_pos (30, 3), rest_local_rot (30, 4))``.

    Hand-made, for mocks and tests only. Real runtimes (Kimodo, MotionBricks) write their own rest
    pose into each motion file; never assume a motion uses this one. Rotations are all identity,
    arms point along ±X (the character's left is +X), feet sit on y = 0.
    """
    left = {
        "LeftShoulder": (0.04, 0.12, 0.0), "LeftArm": (0.14, 0.0, 0.0), "LeftForeArm": (0.28, 0.0, 0.0),
        "LeftHand": (0.26, 0.0, 0.0), "LeftHandThumbEnd": (0.06, 0.0, 0.06), "LeftHandMiddleEnd": (0.18, 0.0, 0.0),
        "LeftLeg": (0.09, -0.05, 0.0), "LeftShin": (0.0, -0.42, 0.0), "LeftFoot": (0.0, -0.40, 0.0),
        "LeftToeBase": (0.0, -0.08, 0.14), "LeftEye": (0.03, 0.07, 0.09),
    }
    offsets = {
        "Hips": (0.0, 0.95, 0.0), "Spine1": (0.0, 0.10, 0.0), "Spine2": (0.0, 0.12, 0.0), "Chest": (0.0, 0.13, 0.0),
        "Neck1": (0.0, 0.15, 0.0), "Neck2": (0.0, 0.06, 0.0), "Head": (0.0, 0.07, 0.0), "Jaw": (0.0, -0.03, 0.08),
        **left,
        **{"Right" + k[4:]: (-x, y, z) for k, (x, y, z) in left.items()},
    }
    pos = np.array([offsets[n] for n in SOMA30_JOINTS], dtype=np.float32)
    return pos, _identity_quats(len(SOMA30_JOINTS))


def soma_motion(local_rot: np.ndarray, root_pos: np.ndarray, fps: float, **kwargs: Any) -> Motion:
    """A SOMA-30 motion on the :func:`default_soma_rest` skeleton (mocks and tests)."""
    rest_pos, rest_rot = default_soma_rest()
    return Motion(fps=fps, joint_names=list(SOMA30_JOINTS), parents=np.array(SOMA30_PARENTS),
                  rest_local_pos=kwargs.pop("rest_local_pos", rest_pos),
                  rest_local_rot=kwargs.pop("rest_local_rot", rest_rot),
                  local_rot=local_rot, root_pos=root_pos, **kwargs)


def resample(m: Motion, fps: float) -> Motion:
    """``m`` at another frame rate: rotations slerped, positions and contacts interpolated linearly.

    The first frame is kept and the motion lasts no longer than the original.
    """
    if not fps > 0:
        raise FormatError(f"fps must be positive, not {fps}")
    validate_motion(m)
    if abs(fps - m.fps) < 1e-9:
        return m.copy()
    t_old = m.num_frames
    t_new = int(math.floor((t_old - 1) * fps / m.fps + 1e-6)) + 1
    src = np.arange(t_new) * (m.fps / fps)  # positions in old frames
    i0 = np.clip(np.floor(src).astype(int), 0, t_old - 1)
    i1 = np.minimum(i0 + 1, t_old - 1)
    w = (src - i0).astype(np.float64)
    rot = quat_slerp(m.local_rot[i0], m.local_rot[i1], w)
    root = m.root_pos[i0] * (1 - w[:, None]) + m.root_pos[i1] * w[:, None]
    contacts = m.foot_contacts[i0] * (1 - w[:, None]) + m.foot_contacts[i1] * w[:, None]
    seg = np.clip(np.round(m.segments.astype(np.float64) * (fps / m.fps)), 0, t_new).astype(np.int32)
    seg[m.segments[:, 1] == t_old, 1] = t_new  # a segment that ran to the end still does
    seg = seg[seg[:, 1] > seg[:, 0]]
    if not len(seg):
        seg = np.array([[0, t_new]], dtype=np.int32)
    return Motion(fps=fps, joint_names=list(m.joint_names), parents=m.parents.copy(),
                  rest_local_pos=m.rest_local_pos.copy(), rest_local_rot=m.rest_local_rot.copy(),
                  local_rot=rot, root_pos=root, foot_contacts=contacts, segments=seg, meta=copy.deepcopy(m.meta))


def concat(a: Motion, b: Motion) -> Motion:
    """``b`` played after ``a`` (resampled to ``a``'s frame rate if needed), with both sets of segments.

    The skeletons must match (names and parents); ``a``'s rest pose and meta are kept. Frames are
    joined as they are: put ``b`` where it should start (root position, facing) before joining.
    """
    validate_motion(a)
    validate_motion(b)
    if list(a.joint_names) != list(b.joint_names) or not np.array_equal(a.parents, b.parents):
        raise FormatError("can't join motions with different skeletons")
    if abs(a.fps - b.fps) > 1e-9:
        b = resample(b, a.fps)
    seg = np.concatenate([a.segments, b.segments + a.num_frames]).astype(np.int32)
    return Motion(fps=a.fps, joint_names=list(a.joint_names), parents=a.parents.copy(),
                  rest_local_pos=a.rest_local_pos.copy(), rest_local_rot=a.rest_local_rot.copy(),
                  local_rot=np.concatenate([a.local_rot, b.local_rot]),
                  root_pos=np.concatenate([a.root_pos, b.root_pos]),
                  foot_contacts=np.concatenate([a.foot_contacts, b.foot_contacts]),
                  segments=seg, meta=copy.deepcopy(a.meta))


def _euler_zyx_deg(q: np.ndarray) -> np.ndarray:
    """Angles ``(z, y, x)`` in degrees with ``R = Rz(z) · Ry(y) · Rx(x)``, BVH's "Zrotation Yrotation Xrotation"."""
    r = quat_to_matrix(q)
    sy = np.clip(-r[..., 2, 0], -1.0, 1.0)
    y = np.arcsin(sy)
    gimbal = np.abs(sy) > 1 - 1e-6
    z = np.where(gimbal, np.arctan2(-r[..., 0, 1], r[..., 1, 1]), np.arctan2(r[..., 1, 0], r[..., 0, 0]))
    x = np.where(gimbal, 0.0, np.arctan2(r[..., 2, 1], r[..., 2, 2]))
    return np.degrees(np.stack([z, y, x], axis=-1))


def motion_to_bvh(m: Motion, *, scale: float = 1.0) -> str:
    """``m`` as BVH text.

    OFFSETs are the rest offsets (times ``scale``; 1.0 keeps metres, 100 gives centimetres), except
    the root's, which is zero: its six channels (``X/Y/Z position``, then ``Z Y X rotation``) give its
    absolute position, so readers that add the OFFSET and readers that don't agree. Every other joint
    has three channels; a leaf joint ends in an ``End Site`` a short way further along its bone. Angles are in
    degrees, ``Frame Time`` is ``1 / fps``. The rotations are ``local_rot`` as stored: a BVH reader
    showing the rest pose sees identity rotations, which equals our rest pose only when
    ``rest_local_rot`` is identity (true for SOMA motions from CORE's runtimes and mocks).
    """
    validate_motion(m)
    children: dict[int, list[int]] = {i: [] for i in range(m.num_joints)}
    for k in range(1, m.num_joints):
        children[int(m.parents[k])].append(k)
    lines: list[str] = ["HIERARCHY"]
    order: list[int] = []

    def fmt(v: Iterable[float]) -> str:
        return " ".join(f"{float(x):.6f}" for x in v)

    def write(k: int, depth: int) -> None:
        pad = "  " * depth
        if k == 0:
            lines.append(f"ROOT {m.joint_names[k]}")
        else:
            lines.append(f"{pad}JOINT {m.joint_names[k]}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET {fmt(np.zeros(3) if k == 0 else m.rest_local_pos[k] * scale)}")
        if k == 0:
            lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation")
        else:
            lines.append(f"{pad}  CHANNELS 3 Zrotation Yrotation Xrotation")
        order.append(k)
        for c in children[k]:
            write(c, depth + 1)
        if not children[k]:
            bone = m.rest_local_pos[k].astype(np.float64) if k else np.array([0.0, 1.0, 0.0])
            length = float(np.linalg.norm(bone))
            # a quarter of the bone's length, 1..10 cm, in the bone's direction (up for a lone root)
            tip = bone / length * min(0.1, max(0.01, 0.25 * length)) if length > 1e-9 else np.array([0.0, 0.05, 0.0])
            lines.append(f"{pad}  End Site")
            lines.append(f"{pad}  {{")
            lines.append(f"{pad}    OFFSET {fmt(tip * scale)}")
            lines.append(f"{pad}  }}")
        lines.append(f"{pad}}}")

    write(0, 0)
    angles = _euler_zyx_deg(m.local_rot[:, order])  # (T, J, 3)
    root = m.root_pos.astype(np.float64) * scale
    lines += ["MOTION", f"Frames: {m.num_frames}", f"Frame Time: {1.0 / m.fps:.8f}"]
    for t in range(m.num_frames):
        lines.append(fmt(root[t]) + " " + fmt(angles[t].reshape(-1)))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- core-posekeys v1


def _load_json(source: Any, what: str) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    try:
        if isinstance(source, (bytes, bytearray)):
            data = json.loads(source.decode("utf-8"))
        elif isinstance(source, str) and source.lstrip().startswith("{"):
            data = json.loads(source)
        else:
            data = json.loads(Path(source).read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise FormatError(f"{what} isn't valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise FormatError(f"{what} must be a JSON object")
    return data


def _write_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def _number(value: Any, what: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise FormatError(f"{what} must be a number")
    if minimum is not None and value < minimum:
        raise FormatError(f"{what} must be at least {minimum}")
    return float(value)


def encode_inline_pose(q: np.ndarray) -> str:
    """A ``(30, 4)`` array of SOMA local quaternions as the base64 text of an ``inline`` pose source."""
    q = np.asarray(q, dtype=np.float32)
    if q.shape != (len(SOMA30_JOINTS), 4):
        raise FormatError(f"an inline pose must have shape ({len(SOMA30_JOINTS)}, 4), not {q.shape}")
    _check_quats("inline pose", q)
    return base64.b64encode(q.astype("<f4").tobytes()).decode("ascii")


def decode_inline_pose(s: str) -> np.ndarray:
    """The ``(30, 4)`` float32 quaternions of an ``inline`` pose source."""
    try:
        raw = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise FormatError("an inline pose must be base64 text") from None
    size = len(SOMA30_JOINTS) * 4 * 4
    if len(raw) != size:
        raise FormatError(f"an inline pose must be {size} bytes (30 x 4 float32), not {len(raw)}")
    q = np.frombuffer(raw, dtype="<f4").reshape(len(SOMA30_JOINTS), 4).astype(np.float32)
    _check_quats("inline pose", q)
    return q


@dataclass
class PoseKey:
    """One key pose: where (``at`` = ground-plane ``[x, z]`` in metres), which way it faces
    (``facing_deg``, 0 = +Z, positive turns towards +X), and optionally how long to hold it and
    when to reach it (seconds from the start).

    ``pose`` is the source of the pose, exactly one of ``{"library": name, "frame"?: int}``,
    ``{"motion": "core://...", "t": seconds}`` or ``{"inline": base64}``. Unknown fields are kept in
    ``extra`` and written back.
    """

    pose: dict[str, Any]
    at: tuple[float, float]
    facing_deg: float = 0.0
    hold_s: float | None = None
    t: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        """``library`` | ``motion`` | ``inline``."""
        return next(k for k in ("library", "motion", "inline") if k in self.pose)

    def inline_quats(self) -> np.ndarray | None:
        return decode_inline_pose(self.pose["inline"]) if "inline" in self.pose else None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {**self.extra, "pose": dict(self.pose), "at": [float(self.at[0]), float(self.at[1])],
                               "facing_deg": float(self.facing_deg)}
        if self.hold_s is not None:
            out["hold_s"] = float(self.hold_s)
        if self.t is not None:
            out["t"] = float(self.t)
        return out


@dataclass
class PoseKeys:
    keys: list[PoseKey]
    skeleton: str = "soma30"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {**self.extra, "format": POSEKEYS_FORMAT, "version": 1, "skeleton": self.skeleton,
                "keys": [k.to_dict() for k in self.keys]}


def _pose_source(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FormatError(f"{where}.pose must be an object")
    kinds = [k for k in ("library", "motion", "inline") if k in value]
    if len(kinds) != 1:
        raise FormatError(f"{where}.pose needs exactly one of library, motion or inline")
    kind = kinds[0]
    if kind == "library":
        if not isinstance(value["library"], str) or not value["library"]:
            raise FormatError(f"{where}.pose.library must be a pose name")
        if "frame" in value and (isinstance(value["frame"], bool) or not isinstance(value["frame"], int) or value["frame"] < 0):
            raise FormatError(f"{where}.pose.frame must be a frame number (0 or more)")
    elif kind == "motion":
        if not isinstance(value["motion"], str) or not value["motion"].startswith("core://"):
            raise FormatError(f"{where}.pose.motion must be a core:// URI")
        if "t" not in value:
            raise FormatError(f"{where}.pose.t (seconds into the motion) is required")
        _number(value["t"], f"{where}.pose.t", minimum=0)
    else:
        if not isinstance(value["inline"], str):
            raise FormatError(f"{where}.pose.inline must be base64 text")
        try:
            decode_inline_pose(value["inline"])
        except FormatError as exc:
            raise FormatError(f"{where}.pose: {exc}") from None
    return dict(value)


def validate_posekeys(pk: PoseKeys) -> None:
    if pk.skeleton != "soma30":
        raise FormatError(f"skeleton must be 'soma30', not {pk.skeleton!r}")
    if not pk.keys:
        raise FormatError("pose keys need at least one key")
    last_t = -math.inf
    for i, key in enumerate(pk.keys):
        where = f"keys[{i}]"
        _pose_source(key.pose, where)
        if len(key.at) != 2:
            raise FormatError(f"{where}.at must be [x, z]")
        for v in key.at:
            _number(v, f"{where}.at")
        _number(key.facing_deg, f"{where}.facing_deg")
        if key.hold_s is not None:
            _number(key.hold_s, f"{where}.hold_s", minimum=0)
        if key.t is not None:
            t = _number(key.t, f"{where}.t", minimum=0)
            if t < last_t:
                raise FormatError(f"{where}.t is earlier than the key before it")
            last_t = t


def load_posekeys(path_or_dict: str | Path | bytes | dict[str, Any]) -> PoseKeys:
    """Read and validate core-posekeys v1 from a path, JSON text/bytes or an already parsed dict."""
    data = _load_json(path_or_dict, "core-posekeys")
    if data.get("format") != POSEKEYS_FORMAT:
        raise FormatError(f"format must be {POSEKEYS_FORMAT!r}, not {data.get('format')!r}")
    if data.get("version") != 1:
        raise FormatError(f"core-posekeys version {data.get('version')!r} isn't supported (this reads version 1)")
    raw_keys = data.get("keys")
    if not isinstance(raw_keys, list):
        raise FormatError("keys must be a list")
    keys = []
    for i, k in enumerate(raw_keys):
        if not isinstance(k, dict):
            raise FormatError(f"keys[{i}] must be an object")
        if "pose" not in k or "at" not in k:
            raise FormatError(f"keys[{i}] needs pose and at")
        at = k["at"]
        if not isinstance(at, (list, tuple)) or len(at) != 2:
            raise FormatError(f"keys[{i}].at must be [x, z]")
        keys.append(PoseKey(pose=_pose_source(k["pose"], f"keys[{i}]"), at=(at[0], at[1]),
                            facing_deg=k.get("facing_deg", 0.0), hold_s=k.get("hold_s"), t=k.get("t"),
                            extra={n: v for n, v in k.items() if n not in ("pose", "at", "facing_deg", "hold_s", "t")}))
    pk = PoseKeys(keys=keys, skeleton=data.get("skeleton", "soma30"),
                  extra={n: v for n, v in data.items() if n not in ("format", "version", "skeleton", "keys")})
    validate_posekeys(pk)
    pk.keys = [PoseKey(pose=k.pose, at=(float(k.at[0]), float(k.at[1])), facing_deg=float(k.facing_deg),
                       hold_s=None if k.hold_s is None else float(k.hold_s), t=None if k.t is None else float(k.t),
                       extra=k.extra) for k in pk.keys]
    return pk


def save_posekeys(path: str | Path, pk: PoseKeys) -> None:
    validate_posekeys(pk)
    _write_json(path, pk.to_dict())


# ---------------------------------------------------------------------------- core-bonemap v1

REST_POSES = ("T", "A", "other")
AXES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


def skeleton_hash(bone_names: Iterable[str], parents: Iterable[int]) -> str:
    """A fingerprint (sha1 hex) of a skeleton's bone names and parent indices, to tell whether a
    bone map was made for this rig."""
    payload = json.dumps({"names": [str(n) for n in bone_names], "parents": [int(p) for p in parents]},
                         separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


@dataclass
class BoneMap:
    """Which bones of a rigged GLB play which SOMA-30 joints.

    ``map`` lists, per SOMA joint, the GLB bones it drives (several when the rig has more bones
    there, e.g. three spine bones for SOMA's two; the motion is spread over them in order). A GLB
    bone may also serve several SOMA joints (a rig with a shorter spine or neck: one bone takes
    both ``Neck1`` and ``Neck2``). ``unmapped`` lists the SOMA joints the rig has no bone for. ``rest`` describes the rig's rest pose (``T`` | ``A`` | ``other``, and the arms' angle below
    horizontal), ``scale`` its size against SOMA (``ratio = leg_length / soma_leg_length``), and
    ``up`` / ``forward`` the rig's axes. ``source`` says where it came from (GLB name, method...).
    """

    skeleton_hash: str
    map: dict[str, list[str]]
    unmapped: list[str] = field(default_factory=list)
    rest: dict[str, Any] = field(default_factory=lambda: {"pose": "T", "arm_angle_deg": 0.0})
    scale: dict[str, float] = field(default_factory=lambda: {"leg_length": 1.0, "soma_leg_length": 1.0, "ratio": 1.0})
    up: str = "+Y"
    forward: str = "+Z"
    is_humanoid: bool = True
    confidence: float = 1.0
    notes: list[str] = field(default_factory=list)
    source: dict[str, Any] = field(default_factory=dict)
    skeleton: str = "soma30"

    def bones_for(self, joint: str) -> list[str]:
        return list(self.map.get(joint, []))

    def joint_for(self, bone: str) -> str | None:
        """The first SOMA joint (in SOMA order) a GLB bone plays, or None."""
        joints = self.joints_for(bone)
        return joints[0] if joints else None

    def joints_for(self, bone: str) -> list[str]:
        """Every SOMA joint a GLB bone plays, in SOMA order."""
        return [j for j in SOMA30_JOINTS if bone in self.map.get(j, ())]

    def to_dict(self) -> dict[str, Any]:
        return {"format": BONEMAP_FORMAT, "version": 1, "skeleton": self.skeleton, "skeleton_hash": self.skeleton_hash,
                "map": {j: list(b) for j, b in self.map.items()}, "unmapped": list(self.unmapped),
                "rest": dict(self.rest), "scale": dict(self.scale), "up": self.up, "forward": self.forward,
                "is_humanoid": bool(self.is_humanoid), "confidence": float(self.confidence),
                "notes": list(self.notes), "source": dict(self.source)}


def validate_bonemap(bm: BoneMap) -> None:
    """Raise :class:`FormatError` unless ``bm`` is a well-formed bone map."""
    if bm.skeleton != "soma30":
        raise FormatError(f"skeleton must be 'soma30', not {bm.skeleton!r}")
    if not isinstance(bm.skeleton_hash, str) or not bm.skeleton_hash:
        raise FormatError("skeleton_hash must be a non-empty string")
    if not isinstance(bm.map, dict):
        raise FormatError("map must be an object of SOMA joint -> [GLB bone names]")
    for joint, bones in bm.map.items():
        if joint not in SOMA30_INDEX:
            raise FormatError(f"map has {joint!r}, which isn't a SOMA-30 joint")
        if not isinstance(bones, list) or not bones or not all(isinstance(b, str) and b for b in bones):
            raise FormatError(f"map[{joint!r}] must be a non-empty list of bone names")
        if len(set(bones)) != len(bones):
            raise FormatError(f"map[{joint!r}] lists a bone twice")
    if not isinstance(bm.unmapped, list) or not all(isinstance(j, str) for j in bm.unmapped):
        raise FormatError("unmapped must be a list of SOMA joint names")
    for j in bm.unmapped:
        if j not in SOMA30_INDEX:
            raise FormatError(f"unmapped has {j!r}, which isn't a SOMA-30 joint")
        if j in bm.map:
            raise FormatError(f"{j} is both mapped and unmapped")
    if not isinstance(bm.rest, dict) or bm.rest.get("pose") not in REST_POSES:
        raise FormatError(f"rest.pose must be one of {', '.join(REST_POSES)}")
    _number(bm.rest.get("arm_angle_deg", 0.0), "rest.arm_angle_deg")
    if not isinstance(bm.scale, dict):
        raise FormatError("scale must be an object")
    for name in ("leg_length", "soma_leg_length", "ratio"):
        if _number(bm.scale.get(name), f"scale.{name}") <= 0:
            raise FormatError(f"scale.{name} must be positive")
    if bm.up not in AXES or bm.forward not in AXES or bm.up[1] == bm.forward[1]:
        raise FormatError("up and forward must be two different axes such as '+Y' and '+Z'")
    if not isinstance(bm.is_humanoid, bool):
        raise FormatError("is_humanoid must be true or false")
    if not 0 <= _number(bm.confidence, "confidence") <= 1:
        raise FormatError("confidence must be between 0 and 1")
    if not isinstance(bm.notes, list) or not all(isinstance(n, str) for n in bm.notes):
        raise FormatError("notes must be a list of strings")
    if not isinstance(bm.source, dict):
        raise FormatError("source must be an object")


def load_bonemap(path_or_dict: str | Path | bytes | dict[str, Any]) -> BoneMap:
    """Read and validate core-bonemap v1 from a path, JSON text/bytes or an already parsed dict."""
    data = _load_json(path_or_dict, "core-bonemap")
    if data.get("format") != BONEMAP_FORMAT:
        raise FormatError(f"format must be {BONEMAP_FORMAT!r}, not {data.get('format')!r}")
    if data.get("version") != 1:
        raise FormatError(f"core-bonemap version {data.get('version')!r} isn't supported (this reads version 1)")
    for name in ("skeleton_hash", "map"):
        if name not in data:
            raise FormatError(f"core-bonemap needs {name}")
    defaults = BoneMap(skeleton_hash="-", map={})
    bm = BoneMap(skeleton_hash=data["skeleton_hash"], map=data["map"],
                 unmapped=data.get("unmapped", []), rest=data.get("rest", defaults.rest),
                 scale=data.get("scale", defaults.scale), up=data.get("up", "+Y"), forward=data.get("forward", "+Z"),
                 is_humanoid=data.get("is_humanoid", True), confidence=data.get("confidence", 1.0),
                 notes=data.get("notes", []), source=data.get("source", {}), skeleton=data.get("skeleton", "soma30"))
    validate_bonemap(bm)
    bm.map = {j: list(b) for j, b in bm.map.items()}
    bm.confidence = float(bm.confidence)
    bm.scale = {**bm.scale, **{k: float(bm.scale[k]) for k in ("leg_length", "soma_leg_length", "ratio")}}
    return bm


def save_bonemap(path: str | Path, bm: BoneMap) -> None:
    validate_bonemap(bm)
    _write_json(path, bm.to_dict())
