"""Numpy-only motion maths for the MotionBricks service: quaternions, placement, FK and the mock generator.

This file has no relative imports and needs nothing but numpy, because two processes use it: CORE
(planning key targets) and the worker (``worker.py``), which runs in ``.venv-motionbricks`` and puts
this folder on ``sys.path``. The contract's own helpers live in ``chs_server.motion.formats``; the few
here are the ones the worker needs without importing CORE.

Conventions (the motion contract's): metres, +Y up, the character faces +Z, quaternions XYZW.
``facing_deg`` / ``heading_deg`` are yaw about +Y: 0 faces +Z, 90 faces +X.

A *window* is what one key pose stands for in a generation: 4 frames at 30 Hz, ``local_rot (4,J,4)``
and ``root_pos (4,3)`` (a still pose repeats one frame four times). MotionBricks takes 4 context poses
and 1 to 4 target poses; a generation is 6 to 16 tokens of 4 frames (24 to 64 frames).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

FPS = 30
POSES_PER_TOKEN = 4
MIN_TOKENS, MAX_TOKENS = 6, 16
FRAME_FLOATS_HEADER = 3
CONTACTS = 4

# ---------------------------------------------------------------------------- quaternions (XYZW)


def qnorm(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > 1e-12, q / np.maximum(n, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def qconj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([-q[..., :3], q[..., 3:]], axis=-1)


def qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def qaxis(axis: Sequence[float], angle: float | np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    angle = np.asarray(angle, dtype=np.float64)
    s = np.sin(angle / 2)[..., None]
    return np.concatenate([axis * s, np.cos(angle / 2)[..., None]], axis=-1)


def qyaw(deg: float | np.ndarray) -> np.ndarray:
    return qaxis((0.0, 1.0, 0.0), np.radians(deg))


def qbetween(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shortest rotation taking direction ``a`` to direction ``b``."""
    a = np.asarray(a, dtype=np.float64) / max(np.linalg.norm(a), 1e-12)
    b = np.asarray(b, dtype=np.float64) / max(np.linalg.norm(b), 1e-12)
    d = float(np.dot(a, b))
    if d < -0.999999:
        ortho = np.cross(a, (1.0, 0.0, 0.0))
        if np.linalg.norm(ortho) < 1e-6:
            ortho = np.cross(a, (0.0, 1.0, 0.0))
        return qaxis(ortho, math.pi)
    return qnorm(np.concatenate([np.cross(a, b), [1.0 + d]]))


def qslerp(a: np.ndarray, b: np.ndarray, t: float | np.ndarray) -> np.ndarray:
    """Per-quaternion slerp; ``t`` broadcasts against ``a.shape[:-1]``."""
    a, b = np.broadcast_arrays(qnorm(a), qnorm(b))
    t = np.broadcast_to(np.asarray(t, dtype=np.float64), a.shape[:-1])[..., None]
    d = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(d < 0, -b, b)
    d = np.abs(d)
    theta = np.arccos(np.clip(d, -1.0, 1.0))
    sin = np.sin(theta)
    small = sin < 1e-6
    wa = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(small, 1.0, sin))
    wb = np.where(small, t, np.sin(t * theta) / np.where(small, 1.0, sin))
    return qnorm(wa * a + wb * b)


def yaw_of(q: np.ndarray) -> np.ndarray:
    """Heading (degrees about +Y, 0 = +Z) of a root rotation: where its +Z axis points on the ground."""
    f = qrot(q, np.array([0.0, 0.0, 1.0]))
    return np.degrees(np.arctan2(f[..., 0], f[..., 2]))


def direction(deg: float) -> np.ndarray:
    r = math.radians(deg)
    return np.array([math.sin(r), 0.0, math.cos(r)])


def wrap_deg(a: float | np.ndarray) -> float | np.ndarray:
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------- skeletons


def fk(parents: Sequence[int], local_pos: np.ndarray, local_rot: np.ndarray,
       root_pos: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """World positions and rotations. ``local_rot (...,J,4)``; ``local_pos (J,3)`` or ``(...,J,3)``;
    ``root_pos (...,3)`` replaces joint 0's translation when given."""
    local_rot = np.asarray(local_rot, dtype=np.float64)
    lead = local_rot.shape[:-2]
    n = local_rot.shape[-2]
    lpos = np.broadcast_to(np.asarray(local_pos, dtype=np.float64), (*lead, n, 3)).copy()
    if root_pos is not None:
        lpos[..., 0, :] = root_pos
    wpos = np.zeros((*lead, n, 3))
    wrot = np.zeros((*lead, n, 4))
    for j in range(n):
        p = parents[j]
        if p < 0:
            wpos[..., j, :] = lpos[..., j, :]
            wrot[..., j, :] = local_rot[..., j, :]
        else:
            wrot[..., j, :] = qmul(wrot[..., p, :], local_rot[..., j, :])
            wpos[..., j, :] = wpos[..., p, :] + qrot(wrot[..., p, :], lpos[..., j, :])
    return wpos, qnorm(wrot)


def sub_skeleton_locals(names: Sequence[str], parents: Sequence[int], world_pos: np.ndarray, world_rot: np.ndarray,
                        want: Sequence[str], want_parents: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Local rotations and offsets of the joints ``want`` (with hierarchy ``want_parents``) from the world
    transforms of a bigger skeleton that holds them, possibly with joints in between. Returns
    ``(local_pos (...,K,3), local_rot (...,K,4))``; joint 0's local position is its world position."""
    index = {n: i for i, n in enumerate(names)}
    missing = [w for w in want if w not in index]
    if missing:
        raise ValueError(f"the skeleton has no joint(s) {', '.join(missing)}")
    idx = [index[w] for w in want]
    wpos = world_pos[..., idx, :]
    wrot = world_rot[..., idx, :]
    lpos = np.zeros_like(wpos)
    lrot = np.zeros_like(wrot)
    for k, p in enumerate(want_parents):
        if p < 0:
            lpos[..., k, :] = wpos[..., k, :]
            lrot[..., k, :] = wrot[..., k, :]
        else:
            inv = qconj(wrot[..., p, :])
            lrot[..., k, :] = qmul(inv, wrot[..., k, :])
            lpos[..., k, :] = qrot(inv, wpos[..., k, :] - wpos[..., p, :])
    return lpos, qnorm(lrot)


def identity_rest(local_rot: np.ndarray, rest_rot: np.ndarray, parents: Sequence[int]) -> np.ndarray:
    """Local rotations re-expressed so that identity is the rest pose (the convention CORE hands MotionBricks):
    each joint's world rotation becomes its change from the rest pose, ``D = W * W_rest^-1``. A motion whose rest
    rotations are identity already comes back unchanged."""
    local_rot = np.asarray(local_rot, dtype=np.float64)
    rest_rot = np.asarray(rest_rot, dtype=np.float64)
    if np.allclose(np.abs(rest_rot[..., 3]), 1.0, atol=1e-6):
        return local_rot
    n = local_rot.shape[-2]
    _, w = fk(parents, np.zeros((n, 3)), local_rot)
    _, w_rest = fk(parents, np.zeros((n, 3)), rest_rot)
    d = qmul(w, qconj(w_rest))
    out = np.zeros_like(d)
    for j, p in enumerate(parents):
        out[..., j, :] = d[..., j, :] if p < 0 else qmul(qconj(d[..., p, :]), d[..., j, :])
    return qnorm(out)


# ---------------------------------------------------------------------------- windows and placement


def still_window(local_rot: np.ndarray, root_pos: np.ndarray) -> dict[str, np.ndarray]:
    return {"local_rot": np.repeat(np.asarray(local_rot, dtype=np.float64)[None], POSES_PER_TOKEN, 0),
            "root_pos": np.repeat(np.asarray(root_pos, dtype=np.float64)[None], POSES_PER_TOKEN, 0)}


def place_window(window: dict[str, np.ndarray], at: Sequence[float] | None, facing_deg: float | None,
                 *, keep_height: bool = True) -> dict[str, np.ndarray]:
    """Move a window so its first frame's root stands over ``at`` = [x, z] facing ``facing_deg``.

    Only the root moves (the way MotionBricks' place_target_poses does it): the window's own ground offset
    and heading are taken out first, so a pose sampled anywhere in a clip lands where it was asked to.
    ``None`` keeps that part of the window's placement as it is."""
    rot = np.array(window["local_rot"], dtype=np.float64)
    pos = np.array(window["root_pos"], dtype=np.float64)
    origin = pos[0].copy()
    yaw0 = float(yaw_of(rot[0, 0]))
    new_yaw = yaw0 if facing_deg is None else float(facing_deg)
    turn = qyaw(new_yaw - yaw0)
    ground = np.array([origin[0], 0.0, origin[2]])
    target = ground if at is None else np.array([float(at[0]), 0.0, float(at[1])])
    rel = pos - ground
    pos = target + qrot(turn, rel)
    if not keep_height:
        pos[:, 1] = rel[:, 1]
    rot[:, 0] = qmul(turn, rot[:, 0])
    return {"local_rot": qnorm(rot), "root_pos": pos}


def transform_window(window: dict[str, np.ndarray], rotation: np.ndarray, translation: np.ndarray) -> dict[str, np.ndarray]:
    """Premultiply the window's root by a rigid transform (rotation XYZW, translation)."""
    rot = np.array(window["local_rot"], dtype=np.float64)
    pos = qrot(rotation, np.asarray(window["root_pos"], dtype=np.float64)) + translation
    rot[:, 0] = qmul(rotation, rot[:, 0])
    return {"local_rot": qnorm(rot), "root_pos": pos}


def choose_tokens(start: dict[str, np.ndarray], target: dict[str, np.ndarray], allowed: Sequence[int]) -> int:
    """A plausible generation length (in tokens) for going from ``start``'s last frame to ``target``'s first:
    what the mock uses where MotionBricks would pick a length itself."""
    a_pos, b_pos = start["root_pos"][-1], target["root_pos"][0]
    dist = float(np.linalg.norm((b_pos - a_pos)[[0, 2]]))
    turn = abs(float(wrap_deg(yaw_of(target["local_rot"][0, 0]) - yaw_of(start["local_rot"][-1, 0]))))
    d = np.sum(qnorm(start["local_rot"][-1]) * qnorm(target["local_rot"][0]), axis=-1)
    pose_change = float(np.mean(2 * np.degrees(np.arccos(np.clip(np.abs(d), 0, 1)))))
    seconds = max(dist / 1.3, turn / 150.0, pose_change / 60.0, 0.8)
    want = round(seconds * FPS / POSES_PER_TOKEN)
    allowed = sorted(allowed) or [MIN_TOKENS]
    return min(allowed, key=lambda n: (abs(n - want), n))


def token_range(lo: int, hi: int) -> tuple[int, ...]:
    lo, hi = max(MIN_TOKENS, int(lo)), min(MAX_TOKENS, int(hi))
    if lo > hi:
        raise ValueError(f"segment_tokens must be a range within [{MIN_TOKENS}, {MAX_TOKENS}]")
    return tuple(range(lo, hi + 1))


# ---------------------------------------------------------------------------- the mock generator


class Rig:
    """Joint indices the procedural parts of the mock need, found by SOMA name."""

    def __init__(self, names: Sequence[str]) -> None:
        index = {n: i for i, n in enumerate(names)}
        self.n = len(names)
        get = lambda name: index.get(name, -1)  # noqa: E731
        self.legs = (get("LeftLeg"), get("RightLeg"))
        self.shins = (get("LeftShin"), get("RightShin"))
        self.arms = (get("LeftArm"), get("RightArm"))
        self.forearms = (get("LeftForeArm"), get("RightForeArm"))


def _swing(rot: np.ndarray, rig: Rig, phase: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """Add a walk cycle on top of ``rot (T,J,4)``: legs and arms swing about their local X axis."""
    out = rot.copy()
    amount = np.asarray(amount, dtype=np.float64)
    x = (1.0, 0.0, 0.0)
    for side, sign in ((0, 1.0), (1, -1.0)):
        s = np.sin(phase) * sign
        if rig.legs[side] >= 0:
            out[:, rig.legs[side]] = qmul(out[:, rig.legs[side]], qaxis(x, -0.45 * amount * s))
        if rig.shins[side] >= 0:
            bend = 0.55 * amount * np.maximum(0.0, np.sin(phase + (0 if sign > 0 else math.pi) + 1.2))
            out[:, rig.shins[side]] = qmul(out[:, rig.shins[side]], qaxis(x, bend))
        if rig.arms[side] >= 0:
            out[:, rig.arms[side]] = qmul(out[:, rig.arms[side]], qaxis(x, 0.35 * amount * s))
    return qnorm(out)


def _contacts(phase: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """Left heel, left toe, right heel, right toe: both down when still; alternating when stepping."""
    amount = np.asarray(amount, dtype=np.float64)
    left = np.where(np.sin(phase) >= -0.2, 1.0, 0.0)
    right = np.where(np.sin(phase) <= 0.2, 1.0, 0.0)
    moving = amount > 0.15
    left = np.where(moving, left, 1.0)
    right = np.where(moving, right, 1.0)
    return np.stack([left, left, right, right], axis=-1).astype(np.float32)


def mock_transition(prev: dict[str, np.ndarray], target: dict[str, np.ndarray], frames: int, rig: Rig,
                    phase0: float = 0.0) -> tuple[dict[str, np.ndarray], float]:
    """``frames`` new frames from ``prev``'s last frame to exactly ``target``'s first frame.

    Smoothstep over the segment; joint rotations slerp; the root travels in a straight line (with a little
    bob) and turns; legs and arms swing while it covers ground, and the swing fades out before the end,
    so the last frame is the key pose itself. Returns the frames and the walk phase it ended on."""
    a_rot, a_pos = prev["local_rot"][-1], prev["root_pos"][-1]
    b_rot, b_pos = target["local_rot"][0], target["root_pos"][0]
    i = np.arange(1, frames + 1, dtype=np.float64)
    s = smoothstep(i / frames)
    rot = qslerp(np.broadcast_to(a_rot, (frames, *a_rot.shape)), np.broadcast_to(b_rot, (frames, *b_rot.shape)),
                 np.broadcast_to(s[:, None], (frames, a_rot.shape[0])))
    pos = a_pos + (b_pos - a_pos) * s[:, None]
    dist = float(np.linalg.norm((b_pos - a_pos)[[0, 2]]))
    envelope = np.sin(np.pi * i / frames) ** 2  # 0 at both ends
    amount = min(1.0, dist / 1.0) * envelope
    step_len = 0.7  # metres per half cycle
    phase = phase0 + np.pi * dist * s / step_len
    pos = pos.copy()
    pos[:, 1] += 0.025 * amount * np.abs(np.sin(phase))
    rot = _swing(rot, rig, phase, amount)
    rot[-1], pos[-1] = b_rot, b_pos  # exactly the key at the segment's end
    contacts = _contacts(phase, amount)
    contacts[-1] = 1.0
    return {"local_rot": rot, "root_pos": pos, "contacts": contacts}, float(phase[-1])


def mock_hold(prev: dict[str, np.ndarray], frames: int) -> dict[str, np.ndarray]:
    rot = np.repeat(prev["local_rot"][-1:], frames, 0)
    pos = np.repeat(prev["root_pos"][-1:], frames, 0)
    return {"local_rot": rot, "root_pos": pos, "contacts": np.ones((frames, CONTACTS), np.float32)}


def concat_parts(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts], 0) for k in ("local_rot", "root_pos", "contacts")}


def mock_keys(context: dict[str, np.ndarray] | None, targets: list[dict[str, Any]], joint_names: Sequence[str],
              cancelled=lambda: False) -> dict[str, Any]:
    """Keys mode: one generation per target, holds after each. ``targets[i]``: ``window``, ``tokens``
    (allowed counts), ``hold_frames``, ``wait_frames`` (still frames before setting off). With no context
    the first target is where the motion starts (its segment is its hold)."""
    rig = Rig(joint_names)
    parts: list[dict[str, np.ndarray]] = []
    segments: list[list[int]] = []
    n = 0
    phase = 0.0
    prev = context
    for i, t in enumerate(targets):
        if cancelled():
            raise InterruptedError("cancelled")
        w = {k: np.asarray(v, dtype=np.float64) for k, v in t["window"].items()}
        start = n
        if prev is None:
            first = mock_hold({"local_rot": w["local_rot"][:1], "root_pos": w["root_pos"][:1]}, 1 + int(t.get("hold_frames") or 0))
            parts.append(first)
            n += len(first["root_pos"])
            segments.append([start, n])
            prev = first
            continue
        if t.get("wait_frames"):
            wait = mock_hold(prev, int(t["wait_frames"]))
            parts.append(wait)
            n += int(t["wait_frames"])
            prev = wait
        tokens = choose_tokens(prev, w, t.get("tokens") or token_range(8, 14))
        part, phase = mock_transition(prev, w, tokens * POSES_PER_TOKEN, rig, phase)
        parts.append(part)
        n += len(part["root_pos"])
        prev = part
        end_of_move = n
        if t.get("hold_frames"):
            hold = mock_hold(prev, int(t["hold_frames"]))
            parts.append(hold)
            n += int(t["hold_frames"])
            prev = hold
        segments.append([start, n])
        t["_hit"] = end_of_move - 1
    out = concat_parts(parts)
    out["segments"] = np.asarray(segments, dtype=np.int64).reshape(-1, 2)
    out["hits"] = np.asarray([t.get("_hit", seg[1] - 1) for t, seg in zip(targets, segments)], dtype=np.int64)
    return out


def timeline_at(timeline: list[dict[str, Any]], t: float) -> dict[str, Any]:
    """Speed and heading at time ``t``: linear between entries (heading the short way round), held after the
    last. ``style``/``gait`` switch at their entry's time."""
    if not timeline:
        return {"speed": 0.0, "heading_deg": 0.0, "style": None, "gait": None}
    if t <= timeline[0]["t"]:
        return dict(timeline[0])
    for a, b in zip(timeline, timeline[1:]):
        if a["t"] <= t < b["t"]:
            u = (t - a["t"]) / max(b["t"] - a["t"], 1e-6)
            dh = float(wrap_deg(b["heading_deg"] - a["heading_deg"]))
            return {**a, "speed": a["speed"] + (b["speed"] - a["speed"]) * u, "heading_deg": a["heading_deg"] + dh * u}
    return dict(timeline[-1])


def mock_locomotion(start: dict[str, np.ndarray], base_pose: np.ndarray, timeline: list[dict[str, Any]],
                    duration_s: float, joint_names: Sequence[str], allowed: Sequence[int],
                    cancelled=lambda: False) -> dict[str, Any]:
    """Locomotion mode: follow speed/heading over time from ``start``'s last frame. The body blends into
    ``base_pose`` (the gait's pose) and swings legs and arms by speed; the root turns towards the heading
    at a limited rate and accelerates smoothly. Segments are cut every generation-length's worth of frames."""
    rig = Rig(joint_names)
    frames = max(1, int(round(duration_s * FPS)))
    dt = 1.0 / FPS
    rot0 = np.asarray(start["local_rot"][-1], dtype=np.float64)
    pos = np.asarray(start["root_pos"][-1], dtype=np.float64).copy()
    yaw = float(yaw_of(rot0[0]))
    speed = 0.0
    phase = 0.0
    body = rot0.copy()
    base = np.asarray(base_pose, dtype=np.float64)
    rots, poss, amounts, phases = [], [], [], []
    for f in range(frames):
        if f % 64 == 0 and cancelled():
            raise InterruptedError("cancelled")
        want = timeline_at(timeline, (f + 1) * dt)
        speed += (float(want["speed"]) - speed) * min(1.0, dt * 3.0)
        turn = float(wrap_deg(float(want["heading_deg"]) - yaw))
        yaw += max(-240.0 * dt, min(240.0 * dt, turn * min(1.0, dt * 6.0)))
        pos = pos + direction(yaw) * speed * dt
        phase += math.pi * speed * dt / 0.7
        body = qslerp(body, base, min(1.0, dt * 4.0))
        r = body.copy()
        r[0] = qmul(qyaw(yaw - float(yaw_of(body[0]))), body[0])
        rots.append(r)
        p = pos.copy()
        p[1] = start["root_pos"][-1][1]
        poss.append(p)
        amounts.append(min(1.0, speed / 1.2))
        phases.append(phase)
    rot = _swing(np.asarray(rots), rig, np.asarray(phases), np.asarray(amounts))
    root = np.asarray(poss)
    root[:, 1] += 0.025 * np.asarray(amounts) * np.abs(np.sin(np.asarray(phases)))
    contacts = _contacts(np.asarray(phases), np.asarray(amounts))
    seg_len = POSES_PER_TOKEN * (sorted(allowed)[len(allowed) // 2] if allowed else 12)
    cuts = list(range(0, frames, seg_len)) + [frames]
    segments = [[a, b] for a, b in zip(cuts, cuts[1:]) if b > a]
    return {"local_rot": rot, "root_pos": root, "contacts": contacts,
            "segments": np.asarray(segments, dtype=np.int64).reshape(-1, 2)}


def pack_frames(local_rot: np.ndarray, root_pos: np.ndarray, contacts: np.ndarray) -> np.ndarray:
    """Frames as the live socket's float32 rows: ``[root xyz, J x quat xyzw, 4 contacts]`` (127 for SOMA30)."""
    local_rot = np.asarray(local_rot, dtype=np.float32)
    t = local_rot.shape[0]
    return np.concatenate([np.asarray(root_pos, np.float32).reshape(t, 3), local_rot.reshape(t, -1),
                           np.asarray(contacts, np.float32).reshape(t, CONTACTS)], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------- the mock live session


class MockLive:
    """A steerable character for the mock worker: 30 Hz frames, steering by speed and heading, and a queue
    of key moves (each a smoothstep transition, like keys mode)."""

    def __init__(self, start: dict[str, np.ndarray], joint_names: Sequence[str], base_pose: np.ndarray | None = None) -> None:
        self.rig = Rig(joint_names)
        self.rot = np.asarray(start["local_rot"][-1], dtype=np.float64).copy()
        self.pos = np.asarray(start["root_pos"][-1], dtype=np.float64).copy()
        self.height = float(self.pos[1])
        self.base = np.asarray(base_pose if base_pose is not None else self.rot, dtype=np.float64)
        self.yaw = float(yaw_of(self.rot[0]))
        self.speed = 0.0
        self.want_speed = 0.0
        self.want_heading = self.yaw
        self.phase = 0.0
        self.queue: list[np.ndarray] = []  # pending packed frames of a key move
        self.frames_out = 0

    def steer(self, speed: float | None = None, heading_deg: float | None = None) -> None:
        if speed is not None:
            self.want_speed = max(0.0, float(speed))
        if heading_deg is not None:
            self.want_heading = float(heading_deg)
        self.queue = []  # steering takes over from a key move

    def key(self, windows: list[dict[str, np.ndarray]] | dict[str, np.ndarray], tokens: Sequence[int],
            holds: Sequence[int] | None = None) -> int:
        """Move through one or more key windows (a primitive is several), holding each ``holds[i]`` frames.
        Returns the frames queued."""
        if isinstance(windows, dict):
            windows = [windows]
        prev = {"local_rot": self.rot[None], "root_pos": self.pos[None]}
        rows: list[np.ndarray] = []
        w = prev
        for i, win in enumerate(windows):
            w = {k: np.asarray(v, dtype=np.float64) for k, v in win.items()}
            n = choose_tokens(prev, w, tokens) * POSES_PER_TOKEN
            part, self.phase = mock_transition(prev, w, n, self.rig, self.phase)
            rows.extend(pack_frames(part["local_rot"], part["root_pos"], part["contacts"]))
            prev = part
            hold = int(holds[i]) if holds and i < len(holds) else 0
            if hold:
                h = mock_hold(part, hold)
                rows.extend(pack_frames(h["local_rot"], h["root_pos"], h["contacts"]))
        self.queue = rows
        self.want_speed = self.speed = 0.0
        self.want_heading = float(yaw_of(w["local_rot"][0, 0]))
        self.base = w["local_rot"][0].copy()
        self.height = float(w["root_pos"][0][1])
        return len(rows)

    def step(self) -> np.ndarray:
        self.frames_out += 1
        if self.queue:
            row = self.queue.pop(0)
            j = self.rig.n
            self.pos = row[:3].astype(np.float64)
            self.rot = row[3:3 + 4 * j].reshape(j, 4).astype(np.float64)
            self.yaw = float(yaw_of(self.rot[0]))
            return row
        dt = 1.0 / FPS
        self.speed += (self.want_speed - self.speed) * min(1.0, dt * 3.0)
        turn = float(wrap_deg(self.want_heading - self.yaw))
        self.yaw += max(-240.0 * dt, min(240.0 * dt, turn * min(1.0, dt * 6.0)))
        self.pos = self.pos + direction(self.yaw) * self.speed * dt
        self.phase += math.pi * self.speed * dt / 0.7
        body = qslerp(self.rot, self.base, min(1.0, dt * 4.0))
        body[0] = qmul(qyaw(self.yaw - float(yaw_of(body[0]))), body[0])
        self.rot = qnorm(body)
        amount = np.array([min(1.0, self.speed / 1.2)])
        shown = _swing(self.rot[None], self.rig, np.array([self.phase]), amount)
        pos = self.pos.copy()
        pos[1] = self.height + 0.025 * amount[0] * abs(math.sin(self.phase))
        return pack_frames(shown, pos[None], _contacts(np.array([self.phase]), amount))[0]
