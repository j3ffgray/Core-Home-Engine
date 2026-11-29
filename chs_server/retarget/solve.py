"""SOMA motion onto a character's own bones: the maths, numpy only.

How a pose is carried over
--------------------------
Both skeletons are compared in world space at rest. For every SOMA joint ``j`` the solver takes the
world-space change from SOMA's rest pose, ``D_j = W_j(t) · W_j(rest)⁻¹``, and gives it to the character
bones mapped to ``j``: a bone's world rotation becomes ``D_j · A_b⁻¹ · W_b(rest)``. ``A_b`` is the rest
correction: the shortest turn from SOMA's bone direction to the character's at rest, so an A-posed
character still gets SOMA's arm directions (only limbs get one; the spine, neck and head keep their own
posture). Local rotations follow from the world ones through the character's own hierarchy, so bones
in between that aren't mapped (twist bones, extra spine bones nobody mentioned) simply ride along.

* One SOMA joint spread over several bones (a 5-bone spine): each bone takes a slerp fraction ``i/k``
  of the way from the parent joint's change to the joint's own, so the bend is shared evenly.
* Several SOMA joints on one bone (``Neck1`` and ``Neck2`` on ``neck``): the bone takes the deepest
  joint's change, which already contains the others'.
* Root motion: the hips move by SOMA's root displacement from rest, times ``bonemap.scale.ratio``.
* Foot IK (optional): while a foot's contact is above 0.5 its ankle is pinned where the contact began
  (two-bone IK on thigh / shin, the foot keeps its world rotation); when the contact ends the pin
  eases back to the plain pose over a few frames.

Coordinates: metres, +Y up, characters face +Z, quaternions XYZW. If the bone map says the character
uses other axes (``up`` / ``forward``) every world-space change is turned into its frame first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

EPS = 1e-9
# SOMA joints whose rest direction is matched on the character (an A-pose is lifted to SOMA's T-pose).
LIMB_WORDS = ("Shoulder", "Arm", "Hand", "Leg", "Shin", "Foot", "Toe")
# The child that gives a SOMA joint its direction, where it has more than one.
PRIMARY_CHILD = {"Hips": "Spine1", "Chest": "Neck1", "Head": None, "LeftHand": "LeftHandMiddleEnd",
                 "RightHand": "RightHandMiddleEnd"}
LEGS = (("LeftLeg", "LeftShin", "LeftFoot", 0), ("RightLeg", "RightShin", "RightFoot", 2))  # contact index per foot


class RetargetError(ValueError):
    """The skeleton and the bone map don't fit together; the message says why."""


# ---------------------------------------------------------------------------- quaternions (XYZW, batched)


def qnorm(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > EPS, q / np.where(n > EPS, n, 1.0), np.array([0.0, 0.0, 0.0, 1.0]))


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = aw * bx + ax * bw + ay * bz - az * by
    out[..., 1] = aw * by - ax * bz + ay * bw + az * bx
    out[..., 2] = aw * bz + ax * by - ay * bx + az * bw
    out[..., 3] = aw * bw - ax * bx - ay * by - az * bz
    return out


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.empty(np.broadcast_shapes(u.shape, v.shape))
    out[..., 0] = u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1]
    out[..., 1] = u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2]
    out[..., 2] = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return out


def qconj(q: np.ndarray) -> np.ndarray:
    return np.asarray(q, np.float64) * np.array([-1.0, -1.0, -1.0, 1.0])


def qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = np.asarray(q, np.float64)
    v = np.asarray(v, np.float64)
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * _cross(u, v)
    return v + w * t + _cross(u, t)


def qslerp(a: np.ndarray, b: np.ndarray, t) -> np.ndarray:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    t = np.asarray(t, np.float64)
    if t.ndim:
        t = t[..., None]
    d = np.sum(a * b, -1, keepdims=True)
    b = np.where(d < 0, -b, b)
    d = np.abs(d)
    theta = np.arccos(np.clip(d, -1.0, 1.0))
    s = np.sin(theta)
    small = s < 1e-6
    wa = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(small, 1.0, s))
    wb = np.where(small, t, np.sin(t * theta) / np.where(small, 1.0, s))
    return qnorm(wa * a + wb * b)


def qaxis(axis: np.ndarray, angle) -> np.ndarray:
    axis = np.asarray(axis, np.float64)
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = axis / np.where(n > EPS, n, 1.0)
    half = np.asarray(angle, np.float64)[..., None] / 2.0
    return np.concatenate([axis * np.sin(half), np.cos(half)], -1)


def qbetween(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Shortest rotation taking direction u to direction v (both batched)."""
    u = np.asarray(u, np.float64)
    v = np.asarray(v, np.float64)
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), EPS)
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), EPS)
    d = np.sum(u * v, -1, keepdims=True)
    c = np.cross(u, v)
    q = np.concatenate([c, 1.0 + d], -1)
    # opposite directions: turn half way round any axis perpendicular to u
    opp = (1.0 + d[..., 0]) < 1e-8
    if np.any(opp):
        alt = np.cross(u, np.array([1.0, 0.0, 0.0]))
        alt2 = np.cross(u, np.array([0.0, 1.0, 0.0]))
        alt = np.where(np.linalg.norm(alt, axis=-1, keepdims=True) > 1e-6, alt, alt2)
        q = np.where(opp[..., None], np.concatenate([alt, np.zeros_like(d)], -1), q)
    return qnorm(q)


def qfrom_matrix(m: np.ndarray) -> np.ndarray:
    """A 3x3 rotation matrix (one) to a quaternion."""
    m = np.asarray(m, np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    return qnorm(np.array(q))


def qangle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in radians between two rotations."""
    d = np.abs(np.sum(qnorm(a) * qnorm(b), -1))
    return 2.0 * np.arccos(np.clip(d, -1.0, 1.0))


def qcontinuous(q: np.ndarray) -> np.ndarray:
    """Flip signs along axis 0 so each quaternion is in the same hemisphere as the one before (for LINEAR
    sampling: slerp between neighbours then never takes the long way round)."""
    q = np.array(q, np.float64, copy=True)
    for t in range(1, len(q)):
        flip = np.sum(q[t] * q[t - 1], -1) < 0
        q[t][flip] *= -1
    return q


# ---------------------------------------------------------------------------- transforms (rotation, uniform scale, translation)


def decompose(m: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """4x4 → (rotation quaternion, uniform scale, translation). Non-uniform scale is averaged."""
    m = np.asarray(m, np.float64)
    L = m[:3, :3]
    s = np.linalg.norm(L, axis=0)
    s = np.where(s > EPS, s, 1.0)
    R = L / s
    if np.linalg.det(R) < 0:  # a mirror: keep a proper rotation, the scale takes the sign
        R[:, 0] = -R[:, 0]
        s[0] = -s[0]
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    return qfrom_matrix(R), float(np.mean(np.abs(s))), m[:3, 3].copy()


def compose(a: tuple, b: tuple) -> tuple:
    """(q, s, t) ∘ (q, s, t), batched over leading axes."""
    qa, sa, ta = a
    qb, sb, tb = b
    return qmul(qa, qb), sa * sb, ta + np.asarray(sa)[..., None] * qrot(qa, tb)


def axis_vector(spec: str) -> np.ndarray:
    spec = (spec or "").strip().upper()
    sign = -1.0 if spec.startswith("-") else 1.0
    letter = spec.lstrip("+-")[:1]
    if letter not in "XYZ" or not letter:
        raise RetargetError(f"can't read the axis {spec!r} (use +X, -Y, +Z …)")
    v = np.zeros(3)
    v["XYZ".index(letter)] = sign
    return v


def frame_rotation(up: str = "+Y", forward: str = "+Z") -> np.ndarray:
    """The rotation from SOMA's frame (+Y up, +Z forward) to the character's."""
    u, f = axis_vector(up), axis_vector(forward)
    if abs(float(np.dot(u, f))) > 0.5:
        raise RetargetError(f"up {up} and forward {forward} must be different axes")
    M = np.stack([np.cross(u, f), u, f], 1)
    return qfrom_matrix(M)


# ---------------------------------------------------------------------------- the character's skeleton


@dataclass
class Skeleton:
    """A character's bones in hierarchy order (parents first).

    ``pre_*`` is the transform between a bone's parent bone (or the scene root) and the bone's own
    local frame: the nodes in between that aren't bones (an ``Armature`` node with a 90° turn and a
    0.01 scale, say). Rotations XYZW, translations in the parent's units.
    """
    names: list[str]
    parents: np.ndarray            # (N,) index of the parent bone, -1 at the top
    rest_t: np.ndarray             # (N, 3) local translation
    rest_r: np.ndarray             # (N, 4) local rotation
    rest_s: np.ndarray             # (N,) local uniform scale
    pre_r: np.ndarray              # (N, 4)
    pre_s: np.ndarray              # (N,)
    pre_t: np.ndarray              # (N, 3)
    nodes: list[int] = field(default_factory=list)  # glTF node index per bone
    notes: list[str] = field(default_factory=list)  # what the reader had to decide (which skin, …)

    def __post_init__(self) -> None:
        self.parents = np.asarray(self.parents, np.int64)
        n = len(self.names)
        for i, p in enumerate(self.parents):
            if p >= i:
                raise RetargetError("skeleton bones must be listed parents first")
        if len(set(self.names)) != n:
            dup = sorted({x for x in self.names if self.names.count(x) > 1})
            raise RetargetError(f"bone names must be unique; repeated: {', '.join(dup[:5])}")
        self.index = {name: i for i, name in enumerate(self.names)}
        self.depth = np.zeros(n, np.int64)
        for i, p in enumerate(self.parents):
            self.depth[i] = self.depth[p] + 1 if p >= 0 else 0

    def __len__(self) -> int:
        return len(self.names)

    def is_ancestor(self, a: int, b: int) -> bool:
        p = self.parents[b]
        while p >= 0:
            if p == a:
                return True
            p = self.parents[p]
        return False

    def fk(self, local_r: np.ndarray, local_t: np.ndarray | None = None):
        """World (rotation, scale, position) of every bone. ``local_r`` (..., N, 4), ``local_t`` (..., N, 3)
        or None for the rest translations."""
        local_r = np.asarray(local_r, np.float64)
        lead = local_r.shape[:-2]
        n = len(self)
        if local_t is None:
            local_t = np.broadcast_to(self.rest_t, lead + (n, 3))
        wq = np.zeros(lead + (n, 4))
        ws = np.zeros(lead + (n,))
        wp = np.zeros(lead + (n, 3))
        for i in range(n):
            pre = (np.broadcast_to(self.pre_r[i], lead + (4,)), np.broadcast_to(self.pre_s[i], lead), np.broadcast_to(self.pre_t[i], lead + (3,)))
            p = self.parents[i]
            pw = pre if p < 0 else compose((wq[..., p, :], ws[..., p], wp[..., p, :]), pre)
            q, s, t = compose(pw, (local_r[..., i, :], np.broadcast_to(self.rest_s[i], lead), local_t[..., i, :]))
            wq[..., i, :], ws[..., i], wp[..., i, :] = q, s, t
        return wq, ws, wp

    def parent_world(self, i: int, wq, ws, wp):
        pre = (self.pre_r[i], self.pre_s[i], self.pre_t[i])
        p = self.parents[i]
        lead = np.shape(wq)[:-2]
        pre = (np.broadcast_to(pre[0], lead + (4,)), np.broadcast_to(pre[1], lead), np.broadcast_to(pre[2], lead + (3,)))
        return pre if p < 0 else compose((wq[..., p, :], ws[..., p], wp[..., p, :]), pre)


# ---------------------------------------------------------------------------- the bone map


@dataclass
class MapInfo:
    map: dict[str, list[str]]
    ratio: float
    up: str
    forward: str
    raw: dict[str, Any]
    leg_length: float | None = None


def bonemap_info(bonemap: Any) -> MapInfo:
    """A core-bonemap v1 document (dict) or an object with the same fields (``formats.BoneMap``)."""
    if not isinstance(bonemap, dict):
        if hasattr(bonemap, "to_json"):
            bonemap = bonemap.to_json()
        elif hasattr(bonemap, "to_dict"):
            bonemap = bonemap.to_dict()
        else:
            import dataclasses

            if dataclasses.is_dataclass(bonemap):
                bonemap = dataclasses.asdict(bonemap)
            else:
                bonemap = {k: getattr(bonemap, k) for k in ("map", "scale", "up", "forward", "rest") if hasattr(bonemap, k)}
    if bonemap.get("is_humanoid") is False:
        notes = "; ".join(str(n) for n in (bonemap.get("notes") or [])[:2])
        raise RetargetError("the bone map says this skeleton isn't a humanoid, so SOMA motion can't drive it"
                            + (f" ({notes})" if notes else "") + ". Fix the map (a bone_map override) or use another rig")
    m = bonemap.get("map")
    if not isinstance(m, dict) or not m:
        raise RetargetError("the bone map has no 'map' of SOMA joints to bones")
    out: dict[str, list[str]] = {}
    for joint, bones in m.items():
        if bones is None:
            continue
        if isinstance(bones, str):
            bones = [bones]
        bones = [str(b) for b in bones if b]
        if bones:
            out[str(joint)] = bones
    scale = bonemap.get("scale") or {}
    if not isinstance(scale, dict):
        scale = {"ratio": getattr(scale, "ratio", None)}
    ratio = scale.get("ratio")
    try:
        ratio = float(ratio) if ratio is not None else 1.0
    except (TypeError, ValueError):
        raise RetargetError(f"bone map scale.ratio isn't a number: {ratio!r}") from None
    if not np.isfinite(ratio) or ratio <= 0:
        raise RetargetError(f"bone map scale.ratio must be above 0 (got {ratio})")
    leg = scale.get("leg_length")
    try:
        leg = float(leg) if leg is not None else None
    except (TypeError, ValueError):
        leg = None
    if leg is not None and not (np.isfinite(leg) and leg > 0):
        leg = None
    return MapInfo(out, ratio, str(bonemap.get("up") or "+Y"), str(bonemap.get("forward") or "+Z"), bonemap, leg)


# ---------------------------------------------------------------------------- the solver


def _soma_tables():
    from ..motion import formats

    return list(formats.SOMA30_JOINTS), list(formats.SOMA30_PARENTS)


@dataclass
class FootIK:
    """Pins feet while they're in contact. One per stream (it remembers where each foot was locked)."""
    release_frames: int = 6
    threshold: float = 0.5
    state: list[dict[str, Any]] = field(default_factory=lambda: [{"lock": None, "from": None, "left": 0} for _ in LEGS])
    drop: float = 0.0  # how far the hips are currently lowered to keep pinned feet in reach

    def smooth_drop(self, need: np.ndarray, rate: float) -> np.ndarray:
        """How far the hips go down, frame by frame: at once as far as needed, back up at ``rate`` per frame."""
        out = np.zeros(len(need))
        last = self.drop
        for t, n in enumerate(need):
            last = max(float(n), last - rate)
            out[t] = last
        self.drop = last
        return out

    def targets(self, foot_pos: np.ndarray, contact: np.ndarray, leg: int) -> tuple[np.ndarray, np.ndarray]:
        """foot_pos (T, 3), contact (T,) → (target (T, 3), active (T,) bool), updating this foot's state."""
        st = self.state[leg]
        T = len(foot_pos)
        target = np.array(foot_pos, np.float64, copy=True)
        active = np.zeros(T, bool)
        n = max(1, int(self.release_frames))
        for t in range(T):
            blended = None
            if st["left"] > 0 and st["from"] is not None:
                a = st["left"] / (n + 1)
                blended = a * st["from"] + (1 - a) * foot_pos[t]
            if contact[t] > self.threshold:
                if st["lock"] is None:
                    st["lock"] = blended if blended is not None else np.array(foot_pos[t], np.float64)
                    st["left"], st["from"] = 0, None
                target[t], active[t] = st["lock"], True
            else:
                if st["lock"] is not None:
                    st["from"], st["left"], st["lock"] = st["lock"], n, None
                    a = st["left"] / (n + 1)
                    blended = a * st["from"] + (1 - a) * foot_pos[t]
                if st["left"] > 0 and blended is not None:
                    target[t], active[t] = blended, True
                    st["left"] -= 1
        return target, active


class Retargeter:
    """Precomputes everything that doesn't change from frame to frame for one character + bone map."""

    def __init__(self, glb_skeleton: Skeleton, bonemap: Any, soma_rest_local_pos: np.ndarray, soma_rest_local_rot: np.ndarray,
                 *, soma_names: list[str] | None = None, soma_parents: list[int] | None = None, foot_ik: bool = True) -> None:
        if soma_names is None or soma_parents is None:
            names, parents = _soma_tables()
            soma_names, soma_parents = soma_names or names, soma_parents if soma_parents is not None else parents
        self.sk = sk = glb_skeleton
        self.info = info = bonemap_info(bonemap)
        self.soma_names = list(soma_names)
        self.soma_parents = np.asarray(soma_parents, np.int64)
        self.soma_index = {n: i for i, n in enumerate(self.soma_names)}
        J = len(self.soma_names)
        self.rest_pos = np.asarray(soma_rest_local_pos, np.float64).reshape(J, 3)
        self.rest_rot = qnorm(np.asarray(soma_rest_local_rot, np.float64).reshape(J, 4))
        self.foot_ik = foot_ik
        self.ratio = info.ratio
        self.C = frame_rotation(info.up, info.forward)
        self.Ci = qconj(self.C)
        self.warnings: list[str] = list(getattr(sk, "notes", []) or [])

        # SOMA at rest, in world space
        self.soma_depth = np.zeros(J, np.int64)
        self.soma_wq = np.zeros((J, 4))
        self.soma_wp = np.zeros((J, 3))
        for j in range(J):
            p = self.soma_parents[j]
            if p >= j:
                raise RetargetError("SOMA joints must be listed parents first")
            if p < 0:
                self.soma_wq[j], self.soma_wp[j] = self.rest_rot[j], self.rest_pos[j]
            else:
                self.soma_depth[j] = self.soma_depth[p] + 1
                self.soma_wq[j] = qmul(self.soma_wq[p], self.rest_rot[j])
                self.soma_wp[j] = self.soma_wp[p] + qrot(self.soma_wq[p], self.rest_pos[j])
        self.soma_root = int(np.flatnonzero(self.soma_parents < 0)[0])
        # Root travel scale: the character's leg against *this* motion's own SOMA rest leg (motions from
        # different runtimes carry different rests); the bone map's ratio (made against the default rest)
        # only when the leg can't be measured.
        self.ratio_source = "bonemap scale.ratio"
        self.soma_leg_length = None
        feet = [self.soma_index.get(n) for n in ("LeftFoot", "RightFoot")]
        if info.leg_length and self.soma_root is not None and all(f is not None for f in feet):
            soma_leg = float(np.mean([np.linalg.norm(self.soma_wp[f] - self.soma_wp[self.soma_root]) for f in feet]))
            if soma_leg > 1e-6:
                self.soma_leg_length = soma_leg
                self.ratio = info.leg_length / soma_leg
                self.ratio_source = "bonemap leg_length / the motion's rest leg"

        # The character at rest
        self.rest_wq, self.rest_ws, self.rest_wp = sk.fk(sk.rest_r)

        # Which SOMA joint drives which bone
        claims: dict[int, list[str]] = {}
        unknown_joints, missing_bones = [], []
        for joint, bones in info.map.items():
            if joint not in self.soma_index:
                unknown_joints.append(joint)
                continue
            for b in bones:
                if b not in sk.index:
                    missing_bones.append(b)
                    continue
                claims.setdefault(sk.index[b], []).append(joint)
        if unknown_joints:
            self.warnings.append(f"not SOMA joints, ignored: {', '.join(sorted(unknown_joints))}")
        if missing_bones:
            self.warnings.append(f"not in the GLB's skeleton, ignored: {', '.join(sorted(set(missing_bones)))}")
        if not claims:
            raise RetargetError("none of the bone map's bones are in the GLB's skeleton (is it the right bone map?)")
        self.bone_joint: dict[int, int] = {b: max((self.soma_index[j] for j in js), key=lambda k: self.soma_depth[k])
                                           for b, js in claims.items()}
        own: dict[int, list[int]] = {}
        for b, j in self.bone_joint.items():
            own.setdefault(j, []).append(b)
        for j in own:
            own[j].sort(key=lambda b: (sk.depth[b], b))
        self.own = own

        # spreading: each bone's fraction of the way from its base joint's change to its own joint's
        self.drive: list[tuple[int, int, int, float]] = []  # (bone, joint, base joint or -1, fraction)
        for j, bones in own.items():
            base = self.soma_parents[j]
            while base >= 0 and base not in own:
                base = self.soma_parents[base]
            k = len(bones)
            for i, b in enumerate(bones):
                f = (i + 1) / k if base >= 0 else 1.0
                self.drive.append((b, j, int(base), f))
        self.drive.sort(key=lambda d: sk.depth[d[0]])

        # hips: the top bone of the root joint's bones (else the top mapped bone) carries the translation
        root_bones = own.get(self.soma_root)
        if root_bones:
            self.hips = root_bones[0]
        else:
            self.hips = min(self.bone_joint, key=lambda b: (sk.depth[b], b))
            self.warnings.append(f"{self.soma_names[self.soma_root]} isn't mapped; root motion goes on {sk.names[self.hips]}")

        # rest corrections (limbs only), in the character's frame
        self.correction = {b: np.array([0.0, 0.0, 0.0, 1.0]) for b in self.bone_joint}
        self.correction_deg: dict[str, float] = {}
        for b, j, _, _ in self.drive:  # parents first, so inheritance works
            name = self.soma_names[j]
            if not any(w in name for w in LIMB_WORDS):
                continue
            ds = self._soma_dir(j)
            dc = self._char_dir(b, j)
            if ds is not None and dc is not None:
                A = qbetween(qrot(self.C, ds), dc)
            else:  # an end bone: turn with the nearest corrected bone above it
                A = None
                p = sk.parents[b]
                while p >= 0 and A is None:
                    if p in self.correction and self.correction_deg.get(sk.names[p]) is not None:
                        A = self.correction[p]
                    p = sk.parents[p]
                if A is None:
                    continue
            self.correction[b] = A
            self.correction_deg[sk.names[b]] = round(float(np.degrees(qangle(A, np.array([0, 0, 0, 1.0])))), 2)
        # target world rotation at SOMA's rest: A⁻¹ · W(rest)
        self.target_rest = {b: qmul(qconj(self.correction[b]), self.rest_wq[b]) for b in self.bone_joint}

        # legs for foot IK
        self.legs: list[tuple[int, int, int, int] | None] = []
        for thigh_j, shin_j, foot_j, ci in LEGS:
            chain = [own.get(self.soma_index.get(n, -1)) for n in (thigh_j, shin_j, foot_j)]
            if not all(chain):
                self.legs.append(None)
                continue
            a, b, c = chain[0][0], chain[1][0], chain[2][0]
            if sk.is_ancestor(a, b) and sk.is_ancestor(b, c):
                self.legs.append((a, b, c, ci))
            else:
                self.legs.append(None)
                self.warnings.append(f"{thigh_j} → {foot_j} aren't one bone chain; no foot IK on that leg")

        self.up = qrot(self.C, np.array([0.0, 1.0, 0.0]))
        self.leg_lengths = {}
        for i, leg in enumerate(self.legs):
            if leg is not None:
                a, b, c, _ = leg
                self.leg_lengths[i] = float(np.linalg.norm(self.rest_wp[b] - self.rest_wp[a]) + np.linalg.norm(self.rest_wp[c] - self.rest_wp[b]))
        self.leg_reach = max(self.leg_lengths.values(), default=1.0)

    # -- directions at rest ---------------------------------------------------

    def _soma_child(self, j: int) -> int | None:
        name = self.soma_names[j]
        if name in PRIMARY_CHILD:
            c = PRIMARY_CHILD[name]
            return self.soma_index.get(c) if c else None
        kids = np.flatnonzero(self.soma_parents == j)
        return int(kids[0]) if len(kids) == 1 else None

    def _soma_dir(self, j: int) -> np.ndarray | None:
        c = self._soma_child(j)
        if c is None:
            return None
        d = self.soma_wp[c] - self.soma_wp[j]
        return d if np.linalg.norm(d) > 1e-6 else None

    def _char_dir(self, b: int, j: int) -> np.ndarray | None:
        bones = self.own[j]
        i = bones.index(b)
        nxt = None
        if i + 1 < len(bones):
            nxt = bones[i + 1]
        else:
            c = self._soma_child(j)
            if c is not None and c in self.own:
                cand = self.own[c][0]
                if self.sk.is_ancestor(b, cand):
                    nxt = cand
        if nxt is None:
            return None
        d = self.rest_wp[nxt] - self.rest_wp[b]
        return d if np.linalg.norm(d) > 1e-6 else None

    # -- solving --------------------------------------------------------------

    @property
    def mapped(self) -> list[str]:
        return [self.sk.names[b] for b in sorted(self.bone_joint)]

    @property
    def unmapped(self) -> list[str]:
        return [n for i, n in enumerate(self.sk.names) if i not in self.bone_joint]

    @property
    def animated(self) -> list[int]:
        """Bones whose rotation the solver sets (mapped bones)."""
        return sorted(self.bone_joint)

    def soma_world(self, local_rot: np.ndarray) -> np.ndarray:
        local_rot = qnorm(np.asarray(local_rot, np.float64))
        W = np.zeros_like(local_rot)
        for j in range(len(self.soma_names)):
            p = self.soma_parents[j]
            W[..., j, :] = local_rot[..., j, :] if p < 0 else qmul(W[..., p, :], local_rot[..., j, :])
        return W

    def solve_frames(self, local_rot: np.ndarray, root_pos: np.ndarray, contacts: np.ndarray | None = None,
                     *, ik: FootIK | None = None, report: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(T, J, 4) SOMA local rotations + (T, 3) root positions (+ (T, 4) contacts) → hips local translation
        (T, 3) and every bone's local rotation (T, N, 4). ``ik`` carries foot locks across calls."""
        sk = self.sk
        local_rot = np.asarray(local_rot, np.float64)
        T = local_rot.shape[0]
        W = self.soma_world(local_rot)
        D = qmul(W, qconj(self.soma_wq))  # world change from rest, SOMA frame
        D = qmul(qmul(self.C, D), self.Ci)  # … in the character's frame
        disp = np.asarray(root_pos, np.float64).reshape(T, 3) - self.soma_wp[self.soma_root]
        hips_world = self.rest_wp[self.hips] + self.ratio * qrot(self.C, disp)
        targets = {}
        for b, j, base, f in self.drive:
            delta = D[:, j] if base < 0 or f >= 1.0 else qslerp(D[:, base], D[:, j], f)
            targets[b] = qmul(delta, self.target_rest[b])
        lr, lt, wq, ws, wp = self._pose(targets, hips_world, T)
        if contacts is not None and ik is not None:
            contacts = np.asarray(contacts, np.float64).reshape(T, -1)
            before = self.foot_slide(wp, contacts)
            pins = {}
            for leg in range(len(LEGS)):
                if self.legs[leg] is not None:
                    a, _, c, ci = self.legs[leg]
                    pins[leg] = ik.targets(wp[:, c], contacts[:, ci], leg)
            # a pinned ankle the straight leg can't reach: lower the hips (along up) until it can
            need, unreachable = self._hips_drop(wp, pins)
            drop = ik.smooth_drop(need, 0.01 * self.leg_reach)
            if np.any(drop > 0):
                hips_world = hips_world - drop[:, None] * self.up
                lr, lt, wq, ws, wp = self._pose(targets, hips_world, T)
            for leg, (target, active) in pins.items():
                self._ik_leg(leg, lr, wq, ws, wp, target, active)
            if report is not None:
                _, _, wp2 = sk.fk(lr, lt)
                report["foot_slide_m"] = {"before": before, "after": self.foot_slide(wp2, contacts)}
                report["foot_ik"] = {"hips_lowered_frames": int(np.sum(drop > 1e-6)),
                                     "max_hips_drop_m": round(float(drop.max()) if len(drop) else 0.0, 6),
                                     "unreachable_frames": int(unreachable)}
        elif report is not None and contacts is not None:
            s = self.foot_slide(wp, np.asarray(contacts, np.float64).reshape(T, -1))
            report["foot_slide_m"] = {"before": s, "after": s}
        return lt[:, self.hips].copy(), lr

    def _pose(self, targets: dict[int, np.ndarray], hips_world: np.ndarray, T: int):
        """Local rotations / translations and world transforms of every bone, for the target world rotations."""
        sk = self.sk
        lr = np.broadcast_to(sk.rest_r, (T, len(sk), 4)).copy()
        lt = np.broadcast_to(sk.rest_t, (T, len(sk), 3)).copy()
        wq = np.zeros((T, len(sk), 4))
        ws = np.zeros((T, len(sk)))
        wp = np.zeros((T, len(sk), 3))
        for i in range(len(sk)):
            pq, ps, pp = sk.parent_world(i, wq, ws, wp)
            if i in targets:
                lr[:, i] = qnorm(qmul(qconj(pq), targets[i]))
            if i == self.hips:
                lt[:, i] = qrot(qconj(pq), hips_world - pp) / np.asarray(ps)[..., None]
            wq[:, i], ws[:, i], wp[:, i] = compose((pq, ps, pp), (lr[:, i], np.broadcast_to(sk.rest_s[i], (T,)), lt[:, i]))
        return lr, lt, wq, ws, wp

    def _hips_drop(self, wp: np.ndarray, pins: dict) -> tuple[np.ndarray, int]:
        """How far (T,) the hips must go down for every pinned ankle to be within reach, and how many
        frames stay out of reach even then (the pin is too far to the side)."""
        T = wp.shape[0]
        need = np.zeros(T)
        unreachable = np.zeros(T, bool)
        for leg, (target, active) in pins.items():
            a, _, _, _ = self.legs[leg]
            L = self.leg_lengths[leg] * 0.999
            v = target - wp[:, a]
            dist = np.linalg.norm(v, axis=-1)
            vu = v @ self.up
            disc = vu ** 2 - dist ** 2 + L ** 2
            far = active & (dist > L)
            d = np.where(disc >= 0, -vu - np.sqrt(np.maximum(disc, 0.0)), -vu)
            need = np.maximum(need, np.where(far, np.maximum(d, 0.0), 0.0))
            unreachable |= far & (disc < 0)
        return need, int(unreachable.sum())

    def _ik_leg(self, leg: int, lr, wq, ws, wp, target: np.ndarray, active: np.ndarray) -> None:
        sk = self.sk
        a, b, c, _ = self.legs[leg]
        idx = np.flatnonzero(active)
        if not len(idx):
            return
        A, B, Cp, Tg = wp[idx, a], wp[idx, b], wp[idx, c], target[idx]
        lab = np.linalg.norm(B - A, axis=-1)
        lbc = np.linalg.norm(Cp - B, axis=-1)
        at = Tg - A
        lat = np.clip(np.linalg.norm(at, axis=-1), np.abs(lab - lbc) + 1e-5, lab + lbc - 1e-5)

        def unit(v):
            return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), EPS)

        def angle(u, v):
            return np.arccos(np.clip(np.sum(unit(u) * unit(v), -1), -1.0, 1.0))

        ac_ab0 = angle(Cp - A, B - A)
        ba_bc0 = angle(A - B, Cp - B)
        ac_at0 = angle(Cp - A, at)
        ac_ab1 = np.arccos(np.clip((lbc ** 2 - lab ** 2 - lat ** 2) / (-2 * lab * lat), -1, 1))
        ba_bc1 = np.arccos(np.clip((lat ** 2 - lab ** 2 - lbc ** 2) / (-2 * lab * lbc), -1, 1))
        # bend plane: the knee's own, nudged toward the character's forward so a straight leg still bends forward
        fwd = qrot(wq[idx, self.hips], qrot(qconj(self.rest_wq[self.hips]), qrot(self.C, np.array([0.0, 0.0, 1.0]))))
        axis0 = unit(np.cross(Cp - A, (B - A) + 1e-3 * lab[:, None] * fwd))
        axis1 = np.cross(Cp - A, at)
        n1 = np.linalg.norm(axis1, axis=-1, keepdims=True)
        axis1 = np.where(n1 > 1e-9, axis1 / np.where(n1 > 1e-9, n1, 1.0), axis0)
        r0 = qaxis(axis0, ac_ab1 - ac_ab0)
        r1 = qaxis(axis0, ba_bc1 - ba_bc0)
        r2 = qaxis(axis1, ac_at0)
        Ra = qmul(r2, r0)
        # new locals: thigh turns by Ra in world; the knee adds r1; the foot keeps its world rotation
        pqa = sk.parent_world(a, wq, ws, wp)[0][idx]
        pqb = sk.parent_world(b, wq, ws, wp)[0][idx]
        pqc = sk.parent_world(c, wq, ws, wp)[0][idx]
        lr[idx, a] = qnorm(qmul(qconj(pqa), qmul(Ra, wq[idx, a])))
        lr[idx, b] = qnorm(qmul(qconj(pqb), qmul(r1, wq[idx, b])))
        lr[idx, c] = qnorm(qmul(qconj(qmul(qmul(Ra, r1), pqc)), wq[idx, c]))

    def foot_slide(self, wp: np.ndarray, contacts: np.ndarray) -> float:
        """Metres the ankles slide sideways (across the character's up axis) while in contact, summed."""
        up = qrot(self.C, np.array([0.0, 1.0, 0.0]))
        total = 0.0
        for leg in self.legs:
            if leg is None:
                continue
            _, _, c, ci = leg
            P = wp[:, c]
            on = contacts[:, ci] > 0.5
            both = on[1:] & on[:-1]
            d = P[1:] - P[:-1]
            d = d - np.sum(d * up, -1, keepdims=True) * up
            total += float(np.linalg.norm(d, axis=-1)[both].sum())
        return round(total, 6)

    # -- the public shapes ----------------------------------------------------

    def solve(self, soma_local_rot: np.ndarray, soma_root_pos: np.ndarray, contacts: np.ndarray | None = None,
              *, ik: FootIK | None = None) -> tuple[np.ndarray, np.ndarray]:
        """One pose: (J, 4) + (3,) (+ (4,)) → hips translation (3,), local rotations (N, 4). Pass the same
        ``ik`` for every frame of a stream to pin feet across frames."""
        c = None if contacts is None else np.asarray(contacts, np.float64).reshape(1, -1)
        t, r = self.solve_frames(np.asarray(soma_local_rot)[None], np.asarray(soma_root_pos)[None], c, ik=ik)
        return t[0], r[0]

    def solve_clip(self, motion: Any, *, foot_ik: bool | None = None, report: dict | None = None):
        """A ``formats.Motion`` (or anything with local_rot, root_pos, foot_contacts, fps, joint_names) →
        (hips translation (T, 3), local rotations (T, N, 4))."""
        local_rot = self._reorder(np.asarray(motion.local_rot, np.float64), list(motion.joint_names))
        contacts = getattr(motion, "foot_contacts", None)
        use_ik = self.foot_ik if foot_ik is None else foot_ik
        fps = float(getattr(motion, "fps", 30) or 30)
        ik = FootIK(release_frames=max(1, round(0.2 * fps))) if use_ik and contacts is not None else None
        rep = {} if report is None else report
        t, r = self.solve_frames(local_rot, np.asarray(motion.root_pos, np.float64), contacts, ik=ik, report=rep)
        return t, r

    def _reorder(self, local_rot: np.ndarray, names: list[str]) -> np.ndarray:
        if names == self.soma_names:
            return local_rot
        T = local_rot.shape[0]
        out = np.broadcast_to(self.rest_rot, (T, len(self.soma_names), 4)).copy()
        pos = {n: i for i, n in enumerate(names)}
        for j, n in enumerate(self.soma_names):
            if n in pos:
                out[:, j] = local_rot[:, pos[n]]
        return out

    def in_place(self, hips_t: np.ndarray) -> np.ndarray:
        """Hips translations with the travel across the ground taken out: the clip plays on the spot,
        bobbing and crouching stay."""
        pq, _, _ = self.sk.parent_world(self.hips, self.rest_wq, self.rest_ws, self.rest_wp)
        up = qrot(qconj(pq), qrot(self.C, np.array([0.0, 1.0, 0.0])))
        up = up / max(float(np.linalg.norm(up)), EPS)
        rest = self.sk.rest_t[self.hips]
        d = np.asarray(hips_t, np.float64) - rest
        return rest + np.sum(d * up, -1, keepdims=True) * up

    def summary(self) -> dict[str, Any]:
        sk = self.sk
        return {
            "bones": len(sk),
            "hips": sk.names[self.hips],
            "mapped": {sk.names[b]: self.soma_names[j] for b, j in sorted(self.bone_joint.items())},
            "spread": {self.soma_names[j]: [sk.names[b] for b in bs] for j, bs in self.own.items() if len(bs) > 1},
            "unmapped": self.unmapped,
            "rest_correction_deg": self.correction_deg,
            "scale": {"ratio": round(float(self.ratio), 6), "source": self.ratio_source,
                      "bonemap_ratio": self.info.ratio, "leg_length": self.info.leg_length,
                      "motion_soma_leg_length": round(self.soma_leg_length, 6) if self.soma_leg_length else None},
            "frame": {"up": self.info.up, "forward": self.info.forward},
            "foot_ik_legs": [LEGS[i][0].replace("Leg", "") for i, l in enumerate(self.legs) if l is not None],
            "warnings": list(self.warnings),
        }
