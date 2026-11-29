"""Kimodo's SOMA output -> CORE's ``core-motion`` (SOMA30) and ``core-posekeys``.

Kimodo predicts motion on its 30-joint SOMA skeleton (somaskel30) and hands it back expanded to the
77-joint one (somaskel77: full finger and toe chains, hands in a relaxed rest pose). CORE's motion
contract is the 30-joint skeleton, so this picks the 30 back out *by name*:

* each kept joint's global rotation comes from the 77-joint result (``global_rot_mats``, or forward
  kinematics of ``local_rot_mats`` when that is missing), and its local rotation is taken relative to
  its SOMA30 parent, which is not always its parent in the 77 (a thumb tip hangs off the hand);
* each joint's rest offset is measured in its parent's frame from ``posed_joints`` itself, so forward
  kinematics of the converted motion lands every kept joint where Kimodo put it, whatever rest-pose
  convention the 77-joint data used (the finger joints in between are constant, so the offset is too);
* rest rotations are identity: Kimodo's zero pose *is* its rest pose (the standard T-pose);
* foot contacts are Kimodo's own when it gave the four (heel and toe, left then right), otherwise
  estimated from foot height and speed.

numpy only. Coordinates as in the contract and in Kimodo: metres, +Y up, facing +Z, quaternions XYZW.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

from ..motion.formats import (CONTACT_JOINTS, SOMA30_JOINTS, SOMA30_PARENTS, Motion, PoseKey, PoseKeys,
                              encode_inline_pose, fk_world, quat_from_matrix, quat_rotate)

FPS = 30.0
CONTACT_HEIGHT_M = 0.05  # above the joint's own lowest point over the clip
CONTACT_SPEED_MS = 0.35
FORWARD = np.array([0.0, 0.0, 1.0])
# Least time between "auto" keys: MotionBricks makes at least 24 frames (0.8 s) per move between two keys, so
# keys closer than that would stretch its timing.
MIN_KEY_GAP_S = 1.0


class ConvertError(ValueError):
    """The Kimodo result can't be turned into a SOMA30 motion (missing joints, odd shapes)."""


# ---------------------------------------------------------------------------- rotations


def continuous(q: np.ndarray) -> np.ndarray:
    """Flip quaternion signs along time (axis 0) so neighbouring frames sit in the same hemisphere."""
    q = np.array(q, dtype=np.float64, copy=True)
    for t in range(1, len(q)):
        flip = np.sum(q[t] * q[t - 1], axis=-1) < 0
        q[t][flip] *= -1
    return q


def fk_mats(local: np.ndarray, parents: Sequence[int]) -> np.ndarray:
    """(T, J, 3, 3) local rotations -> global rotations, parents before children or not."""
    T, J = local.shape[:2]
    glob = np.empty_like(local, dtype=np.float64)
    for j in _topological(parents):
        p = parents[j]
        glob[:, j] = local[:, j] if p < 0 else glob[:, p] @ local[:, j]
    return glob


def _topological(parents: Sequence[int]) -> list[int]:
    order, seen = [], set()

    def visit(j: int, depth: int = 0) -> None:
        if j in seen:
            return
        if depth > len(parents):
            raise ConvertError("the skeleton's parent list has a cycle")
        p = parents[j]
        if p >= 0:
            visit(p, depth + 1)
        seen.add(j)
        order.append(j)

    for j in range(len(parents)):
        visit(j)
    return order


# ---------------------------------------------------------------------------- Kimodo -> Motion


def _strip_batch(a: Any, ndim: int, name: str) -> np.ndarray | None:
    if a is None:
        return None
    a = np.asarray(a)
    if a.ndim == ndim + 1 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != ndim:
        raise ConvertError(f"{name} has shape {a.shape}; expected {ndim} dimensions for one sample")
    return a


def estimate_contacts(positions: np.ndarray, fps: float, *, height_m: float = CONTACT_HEIGHT_M,
                      speed_ms: float = CONTACT_SPEED_MS) -> np.ndarray:
    """(T, K, 3) foot joint positions -> (T, K) 0/1 contacts: low (near the joint's lowest point in the clip, and
    near the floor) and slow."""
    p = np.asarray(positions, dtype=np.float64)
    T = len(p)
    if T < 2:
        return np.ones(p.shape[:2], dtype=np.float32)
    vel = np.gradient(p, 1.0 / fps, axis=0)
    speed = np.linalg.norm(vel, axis=-1)
    floor = min(0.0, float(p[..., 1].min()))
    lowest = p[..., 1].min(0, keepdims=True)
    # A foot joint whose lowest point is well above the floor (a sit on a high chair, a hang) still counts
    # when it is at its own lowest and still; one that never comes near the floor at all doesn't.
    near_floor = lowest - floor < 0.25
    low = p[..., 1] < lowest + height_m
    contact = low & (speed < speed_ms) & near_floor
    # drop one-frame flickers
    c = contact.astype(np.float32)
    if T >= 3:
        mid = c[1:-1]
        lone = (c[:-2] == c[2:]) & (mid != c[:-2])
        mid[lone] = c[:-2][lone]
    return c


def kimodo_to_motion(result: dict[str, Any], joint_names: Sequence[str], parents: Sequence[int], *,
                     fps: float = FPS, neutral_joints: Any = None, segments: Any = None,
                     meta: dict[str, Any] | None = None) -> Motion:
    """One Kimodo SOMA sample (77 or 30 joints) -> a contract ``Motion`` on SOMA30.

    ``result`` holds Kimodo's arrays for one sample: ``posed_joints`` (T, J, 3) and ``local_rot_mats`` or
    ``global_rot_mats`` (T, J, 3, 3); ``root_positions`` and ``foot_contacts`` are used when present.
    ``joint_names``/``parents`` describe its skeleton; ``neutral_joints`` (J, 3), its rest pose, gives the
    hips' rest height when known. ``segments`` (S, 2) are the prompts' frame ranges.
    """
    names = [str(n) for n in joint_names]
    parents = [int(p) for p in parents]
    if len(names) != len(parents):
        raise ConvertError(f"{len(names)} joint names but {len(parents)} parents")
    posed = _strip_batch(result.get("posed_joints"), 3, "posed_joints")
    if posed is None:
        raise ConvertError("the Kimodo result has no posed_joints")
    posed = posed.astype(np.float64)
    T, J = posed.shape[:2]
    if J != len(names):
        raise ConvertError(f"posed_joints has {J} joints but the skeleton names {len(names)}")
    glob = _strip_batch(result.get("global_rot_mats"), 4, "global_rot_mats")
    if glob is None:
        local = _strip_batch(result.get("local_rot_mats"), 4, "local_rot_mats")
        if local is None:
            raise ConvertError("the Kimodo result has neither global_rot_mats nor local_rot_mats")
        glob = fk_mats(local.astype(np.float64), parents)
    glob = glob.astype(np.float64)
    if glob.shape[:2] != (T, J):
        raise ConvertError(f"rotations have shape {glob.shape}, positions {posed.shape}")

    index = {n: i for i, n in enumerate(names)}
    missing = [n for n in SOMA30_JOINTS if n not in index]
    if missing:
        raise ConvertError("the Kimodo skeleton lacks SOMA30 joints: " + ", ".join(missing))
    idx = [index[n] for n in SOMA30_JOINTS]
    p30 = [int(p) for p in SOMA30_PARENTS]
    g = glob[:, idx]
    pos = posed[:, idx]

    local30 = np.empty_like(g)
    offsets = np.zeros((len(idx), 3))
    jitter = 0.0
    for j, p in enumerate(p30):
        if p < 0:
            local30[:, j] = g[:, j]
            continue
        gp_t = np.swapaxes(g[:, p], -1, -2)
        local30[:, j] = gp_t @ g[:, j]
        rel = np.einsum("tab,tb->ta", gp_t, pos[:, j] - pos[:, p])
        offsets[j] = rel.mean(0)
        jitter = max(jitter, float(np.abs(rel - offsets[j]).max()))

    root = posed[:, idx[0]]
    rp = _strip_batch(result.get("root_positions"), 2, "root_positions")
    if rp is not None and rp.shape == (T, 3) and np.allclose(rp, root, atol=1e-3):
        root = rp.astype(np.float64)
    offsets[0] = _rest_root(offsets, p30, neutral_joints, index.get(SOMA30_JOINTS[0]))

    contacts = _strip_batch(result.get("foot_contacts"), 2, "foot_contacts") if result.get("foot_contacts") is not None else None
    contact_source = "kimodo"
    if contacts is None or contacts.shape != (T, len(CONTACT_JOINTS)):
        cidx = [SOMA30_JOINTS.index(n) for n in CONTACT_JOINTS]
        contacts = estimate_contacts(pos[:, cidx], fps)
        contact_source = "estimated"
    contacts = (np.asarray(contacts, dtype=np.float32) > 0.5).astype(np.float32)

    quats = continuous(quat_from_matrix(local30)).astype(np.float32)
    rest_rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (len(idx), 1))
    if segments is None:
        segments = np.array([[0, T]], dtype=np.int32)
    info = dict(meta or {})
    info.update({"source": info.get("source", "kimodo"), "foot_contacts": contact_source,
                 "rest_offset_jitter_m": round(jitter, 5), "source_joints": J})
    return Motion(
        fps=float(fps), joint_names=list(SOMA30_JOINTS), parents=list(p30),
        rest_local_pos=offsets.astype(np.float32), rest_local_rot=rest_rot,
        local_rot=quats, root_pos=root.astype(np.float32), foot_contacts=contacts,
        segments=np.asarray(segments, dtype=np.int32).reshape(-1, 2), meta=info)


def _rest_root(offsets: np.ndarray, parents: Sequence[int], neutral: Any, root77: int | None) -> np.ndarray:
    """The hips' rest position: from the skeleton's neutral pose when it has one, otherwise standing the rest
    pose on the floor (its lowest foot joint at y = 0)."""
    if neutral is not None and root77 is not None:
        n = np.asarray(neutral, dtype=np.float64)
        if n.ndim == 2 and n.shape[1] == 3 and n[root77, 1] > 0.3:
            return np.array([0.0, float(n[root77, 1]), 0.0])
    world = np.zeros_like(offsets)
    for j in _topological(list(parents)):
        p = parents[j]
        world[j] = 0.0 if p < 0 else world[p] + offsets[j]
    feet = [SOMA30_JOINTS.index(n) for n in CONTACT_JOINTS]
    return np.array([0.0, max(0.0, -float(world[feet, 1].min())), 0.0])


# ---------------------------------------------------------------------------- key poses


def facing_deg(hips_rot: np.ndarray) -> float:
    """Heading of the hips' (x, y, z, w) rotation: the angle of its forward (+Z) about +Y; 0 = facing +Z,
    positive turns towards +X (the contract's ``facing_deg``)."""
    f = quat_rotate(np.asarray(hips_rot, dtype=np.float64), FORWARD)
    if abs(f[0]) < 1e-9 and abs(f[2]) < 1e-9:
        return 0.0
    return round(math.degrees(math.atan2(f[0], f[2])), 3)


def settled_frames(motion: Motion, max_keys: int = 8, *, min_gap_s: float | None = None) -> list[int]:
    """Frames where the body is most still ("settled"), spread over the clip: local minima of the mean joint
    speed (root motion included), with the first and last frames as candidates too."""
    T = motion.num_frames
    if T <= 1:
        return [0]
    fps = float(motion.fps)
    pos, _ = fk_world(motion)
    speed = np.linalg.norm(np.gradient(pos.astype(np.float64), 1.0 / fps, axis=0), axis=-1).mean(-1)
    k = max(1, int(round(fps * 0.1)))
    smooth = np.convolve(np.pad(speed, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    gap = MIN_KEY_GAP_S if min_gap_s is None else float(min_gap_s)
    cands = [0, T - 1] + [t for t in range(1, T - 1) if smooth[t] <= smooth[t - 1] and smooth[t] <= smooth[t + 1]]
    chosen: list[int] = []
    for t in sorted(set(cands), key=lambda t: (smooth[t], t)):
        if len(chosen) >= max_keys:
            break
        if all(abs(t - c) / fps >= gap for c in chosen):
            chosen.append(t)
    return sorted(chosen)


def key_frames(motion: Motion, times: Iterable[float] | str = "auto", *, max_keys: int = 8,
               min_gap_s: float | None = None) -> list[int]:
    """The frames ``extract_keys`` uses: the nearest frame to each time, or the settled frames for "auto"."""
    T = motion.num_frames
    fps = float(motion.fps)
    if isinstance(times, str):
        if times != "auto":
            raise ValueError('times must be a list of seconds or "auto"')
        return settled_frames(motion, max(1, max_keys), min_gap_s=min_gap_s)
    return sorted({min(T - 1, max(0, int(round(float(t) * fps)))) for t in times})[:max(1, max_keys)]


def extract_keys(motion: Motion, times: Iterable[float] | str = "auto", *, max_keys: int = 8,
                 motion_uri: str | None = None, inline: bool = True, min_gap_s: float | None = None) -> PoseKeys:
    """Key poses of a motion as ``core-posekeys``.

    ``times`` = seconds into the motion, or "auto" for its settled frames (at most ``max_keys``, at least
    ``min_gap_s`` apart: default :data:`MIN_KEY_GAP_S`). Each key stands
    where the root is (``at`` = its x, z), faces where the hips face, and has ``t`` = its time in the motion. Its
    ``pose`` points at the source frame, ``{"motion": motion_uri, "t": seconds}``; the contract allows one source
    per pose, so the ``inline`` copy (the frame's 30 local rotations) rides along as a key-level ``"inline"`` field
    that a reader without the motion can fall back on. Without ``motion_uri`` the pose itself is inline.
    """
    fps = float(motion.fps)
    _, rot = fk_world(motion)
    root = np.asarray(motion.root_pos, dtype=np.float64)
    keys = []
    for f in key_frames(motion, times, max_keys=max_keys, min_gap_s=min_gap_s):
        t = round(f / fps, 4)
        b64 = encode_inline_pose(motion.local_rot[f])
        if motion_uri:
            pose: dict[str, Any] = {"motion": motion_uri, "t": t}
            extra = {"inline": b64} if inline else {}
        else:
            pose, extra = {"inline": b64}, {}
        keys.append(PoseKey(pose=pose, at=(round(float(root[f, 0]), 4), round(float(root[f, 2]), 4)),
                            facing_deg=facing_deg(rot[f, 0]), t=t, extra=extra))
    return PoseKeys(keys=keys)


def quat_normalize_f32(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return (q / np.linalg.norm(q, axis=-1, keepdims=True)).astype(np.float32)
