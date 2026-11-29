"""A stand-in for Kimodo: plausible SOMA motion from a prompt, with no model, GPU or download.

Used by the worker in mock mode (tests, UI work, machines without Kimodo). It writes the same
thing the real model does, a Kimodo-style SOMA result on a 77-joint skeleton (``local_rot_mats``,
``global_rot_mats``, ``posed_joints``, ``root_positions``), so CORE's conversion to ``core-motion``
runs exactly as it would on real output.

The motion is keyword driven: "walk"/"run"/"jog" travel forward with a gait cycle, "back" walks
backwards, "turn left/right" turns, "sit"/"crouch"/"squat"/"kneel" lower the hips, "wave" raises the
right arm, "jump" hops, "dance" sways, and anything else idles. Prompts on a timeline blend into each
other over a short transition. The same prompts, duration and seed give the same motion.

numpy only, and no imports from CORE: the worker loads this file by path.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

FPS = 30.0

# Kimodo's somaskel30, in its order, with the parent of each joint.
SOMA30 = [
    ("Hips", None), ("Spine1", "Hips"), ("Spine2", "Spine1"), ("Chest", "Spine2"), ("Neck1", "Chest"),
    ("Neck2", "Neck1"), ("Head", "Neck2"), ("Jaw", "Head"), ("LeftEye", "Head"), ("RightEye", "Head"),
    ("LeftShoulder", "Chest"), ("LeftArm", "LeftShoulder"), ("LeftForeArm", "LeftArm"), ("LeftHand", "LeftForeArm"),
    ("LeftHandThumbEnd", "LeftHand"), ("LeftHandMiddleEnd", "LeftHand"),
    ("RightShoulder", "Chest"), ("RightArm", "RightShoulder"), ("RightForeArm", "RightArm"), ("RightHand", "RightForeArm"),
    ("RightHandThumbEnd", "RightHand"), ("RightHandMiddleEnd", "RightHand"),
    ("LeftLeg", "Hips"), ("LeftShin", "LeftLeg"), ("LeftFoot", "LeftShin"), ("LeftToeBase", "LeftFoot"),
    ("RightLeg", "Hips"), ("RightShin", "RightLeg"), ("RightFoot", "RightShin"), ("RightToeBase", "RightFoot"),
]
NAMES30 = [n for n, _ in SOMA30]
I30 = {n: i for i, n in enumerate(NAMES30)}

# Rest (T-pose) offsets from the parent, in metres: +Y up, facing +Z, the character's left is +X.
HIPS_HEIGHT = 0.95
_BODY_OFFSETS = {
    "Hips": (0.0, HIPS_HEIGHT, 0.0), "Spine1": (0.0, 0.10, -0.01), "Spine2": (0.0, 0.12, 0.0), "Chest": (0.0, 0.12, 0.0),
    "Neck1": (0.0, 0.15, -0.01), "Neck2": (0.0, 0.05, 0.01), "Head": (0.0, 0.06, 0.01), "Jaw": (0.0, -0.02, 0.06),
    "LeftEye": (0.032, 0.07, 0.08), "RightEye": (-0.032, 0.07, 0.08),
    "LeftShoulder": (0.03, 0.10, 0.0), "LeftArm": (0.14, 0.0, 0.0), "LeftForeArm": (0.28, 0.0, 0.0), "LeftHand": (0.26, 0.0, 0.0),
    "RightShoulder": (-0.03, 0.10, 0.0), "RightArm": (-0.14, 0.0, 0.0), "RightForeArm": (-0.28, 0.0, 0.0), "RightHand": (-0.26, 0.0, 0.0),
    "LeftLeg": (0.09, -0.05, 0.0), "LeftShin": (0.0, -0.42, 0.0), "LeftFoot": (0.0, -0.40, 0.0), "LeftToeBase": (0.0, -0.06, 0.13),
    "RightLeg": (-0.09, -0.05, 0.0), "RightShin": (0.0, -0.42, 0.0), "RightFoot": (0.0, -0.40, 0.0), "RightToeBase": (0.0, -0.06, 0.13),
}
THIGH, SHIN = 0.42, 0.40


def skeleton77() -> tuple[list[str], list[int], np.ndarray]:
    """A 77-joint SOMA-like skeleton (names, parent indices, rest offsets): the 30 above plus full finger chains
    (each finger has its own joints between the hand and its tip), toe ends and a head end. Ordered so the 30 are
    interleaved with the rest, as in Kimodo's somaskel77, so a conversion has to pick them by name."""
    joints: list[tuple[str, str | None, tuple[float, float, float]]] = []
    for name, parent in SOMA30:
        if name.endswith(("HandThumbEnd", "HandMiddleEnd")):
            continue  # added inside the finger chains below
        joints.append((name, parent, _BODY_OFFSETS[name]))
        if name in ("LeftHand", "RightHand"):
            side = name[:-4]
            sx = 1.0 if side == "Left" else -1.0
            # thumb: three joints and an end
            p = name
            for k, off in enumerate([(0.03, -0.01, 0.03), (0.03, 0.0, 0.015), (0.025, 0.0, 0.01)], 1):
                joints.append((f"{side}HandThumb{k}", p, (sx * off[0], off[1], off[2])))
                p = f"{side}HandThumb{k}"
            joints.append((f"{side}HandThumbEnd", p, (sx * 0.02, 0.0, 0.005)))
            for finger, z in (("Index", 0.025), ("Middle", 0.0), ("Ring", -0.022), ("Pinky", -0.042)):
                p = name
                for k, off in enumerate([(0.03, 0.0, z), (0.06, 0.0, 0.0), (0.04, 0.0, 0.0), (0.025, 0.0, 0.0)]):
                    jn = f"{side}Hand{finger}{'Meta' if k == 0 else k}"
                    joints.append((jn, p, (sx * off[0], off[1], off[2])))
                    p = jn
                joints.append((f"{side}Hand{finger}End", p, (sx * 0.022, 0.0, 0.0)))
        if name in ("LeftToeBase", "RightToeBase"):
            joints.append((name.replace("Base", "End"), name, (0.0, 0.0, 0.06)))
        if name == "Head":
            joints.append(("HeadEnd", "Head", (0.0, 0.14, 0.0)))
    names = [n for n, _, _ in joints]
    index = {n: i for i, n in enumerate(names)}
    parents = [-1 if p is None else index[p] for _, p, _ in joints]
    offsets = np.array([o for _, _, o in joints], dtype=np.float64)
    assert len(names) == 77, len(names)
    return names, parents, offsets


# ---------------------------------------------------------------------------- rotations


def _rx(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def _ry(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def _rz(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def angles_to_mats(ang: np.ndarray) -> np.ndarray:
    """(..., 3) angles (x, y, z) in radians -> Ry(y) @ Rx(x) @ Rz(z)."""
    return _ry(ang[..., 1]) @ _rx(ang[..., 0]) @ _rz(ang[..., 2])


def fk(local: np.ndarray, root_pos: np.ndarray, parents: list[int], offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward kinematics: (T, J, 3, 3) local rotations and (T, 3) root positions -> global rotations, positions."""
    T, J = local.shape[:2]
    glob = np.empty_like(local)
    pos = np.empty((T, J, 3))
    for j in range(J):
        p = parents[j]
        if p < 0:
            glob[:, j] = local[:, j]
            pos[:, j] = root_pos
        else:
            glob[:, j] = glob[:, p] @ local[:, j]
            pos[:, j] = pos[:, p] + np.einsum("tab,b->ta", glob[:, p], offsets[j])
    return glob, pos


# ---------------------------------------------------------------------------- motions


def _ease(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def classify(text: str) -> dict[str, Any]:
    t = (text or "").lower()
    kind = "idle"
    for words, k in ((("run", "jog", "sprint"), "run"), (("walk", "stroll", "step", "march", "pace"), "walk"),
                     (("sit",), "sit"), (("crouch", "squat", "kneel", "duck"), "crouch"), (("jump", "hop", "leap"), "jump"),
                     (("wave", "greet", "hello"), "wave"), (("dance",), "dance")):
        if any(w in t for w in words):
            kind = k
            break
    turn = 0.0
    if "turn" in t or "circle" in t or "around" in t:
        turn = -1.0 if "right" in t else 1.0
    backward = "backward" in t or "back up" in t or "backs up" in t
    wave = kind == "wave" or ("wave" in t)
    return {"kind": kind, "turn": turn, "backward": backward, "wave": wave}


def _segment_params(spec: dict[str, Any], t: np.ndarray, tl: np.ndarray, rng: np.random.RandomState) -> dict[str, np.ndarray]:
    """Per-frame parameters of one prompt over the whole timeline: joint angles (T, 30, 3), forward speed,
    turn rate, hip height offset, backward offset (to keep the feet planted while sitting)."""
    T = len(t)
    ang = np.zeros((T, 30, 3))
    jitter = 1.0 + 0.12 * (rng.rand() - 0.5)
    phase0 = rng.rand() * 2 * math.pi
    # arms down at the sides from the T-pose, a little forward
    lower = math.radians(72 + 6 * rng.rand())
    ang[:, I30["LeftArm"], 2] = -lower
    ang[:, I30["RightArm"], 2] = lower
    ang[:, I30["LeftForeArm"], 1] = -0.25
    ang[:, I30["RightForeArm"], 1] = 0.25
    speed = np.zeros(T)
    height = 0.015 * np.sin(2 * math.pi * 0.25 * t + phase0)  # breathing
    back = np.zeros(T)
    kind = spec["kind"]
    if kind in ("walk", "run"):
        # Each leg: a stance phase, swinging back at a constant rate with the foot planted (the body moves forward
        # at just the speed that keeps it planted), then a quick swing forward with the knee bent.
        f = (0.9 if kind == "walk" else 1.4) * jitter  # strides per second
        stance = 0.6 if kind == "walk" else 0.42
        amp = math.radians(24 if kind == "walk" else 34) * jitter
        ramp = _ease(tl / 0.6)  # from standing over the first moments of the segment
        a = amp * ramp
        leg = THIGH + SHIN
        direction = -1.0 if spec["backward"] else 1.0
        v = direction * leg * 2 * a * f / stance
        knee = math.radians(45 if kind == "walk" else 85)
        cyc0 = (f * t + phase0 / (2 * math.pi)) % 1.0
        thetas = []
        for side, offset in (("Left", 0.0), ("Right", 0.5)):
            c = (cyc0 + offset) % 1.0
            on = c < stance
            sw = np.clip((c - stance) / (1 - stance), 0, 1)
            theta = np.where(on, a * (1 - 2 * c / stance), -a + 2 * a * _ease(sw))  # + = leg forward
            bend = np.where(on, 0.05 * ramp, knee * ramp * np.sin(math.pi * sw))
            ang[:, I30[f"{side}Leg"], 0] = -direction * theta - 0.6 * bend * (1 - on)
            ang[:, I30[f"{side}Shin"], 0] = bend
            ang[:, I30[f"{side}Foot"], 0] = direction * theta * on - 0.3 * bend
            ang[:, I30[f"{'Right' if side == 'Left' else 'Left'}Arm"], 0] = -direction * 0.7 * theta
            thetas.append(np.where(on, np.abs(theta), np.inf))
        if kind == "run":
            ang[:, I30["LeftForeArm"], 1] = -1.3
            ang[:, I30["RightForeArm"], 1] = 1.3
            ang[:, I30["Spine1"], 0] = 0.12 * ramp
        ang[:, I30["Spine2"], 1] = 0.25 * ang[:, I30["LeftLeg"], 0]  # counter-rotation of the torso
        lowest = np.minimum(*thetas)
        lowest = np.where(np.isfinite(lowest), lowest, a)  # a flight phase (running): as at the end of stance
        height = height - leg * (1 - np.cos(lowest))  # the hips ride over the planted foot
        speed[:] = v
    elif kind in ("sit", "crouch"):
        down = _ease(tl / (1.1 if kind == "sit" else 0.8))
        hip = math.radians(88 if kind == "sit" else 100) * down
        knee = math.radians(90 if kind == "sit" else 125) * down
        ang[:, I30["LeftLeg"], 0] = -hip
        ang[:, I30["RightLeg"], 0] = -hip
        ang[:, I30["LeftShin"], 0] = knee
        ang[:, I30["RightShin"], 0] = knee
        ankle = knee - hip
        ang[:, I30["LeftFoot"], 0] = -ankle
        ang[:, I30["RightFoot"], 0] = -ankle
        ang[:, I30["Spine1"], 0] = (0.25 if kind == "sit" else 0.45) * down
        drop_hip = THIGH * (1 - np.cos(hip)) + SHIN * (1 - np.cos(ankle))
        height = height - drop_hip
        back = THIGH * np.sin(hip) - SHIN * np.sin(ankle)
        if kind == "crouch":
            ang[:, I30["LeftArm"], 0] = -0.6 * down
            ang[:, I30["RightArm"], 0] = -0.6 * down
    elif kind == "jump":
        period = 1.15 * jitter
        cyc = (tl % period) / period
        air = np.clip((cyc - 0.35) / 0.4, 0, 1)
        prep = np.where(cyc < 0.35, np.sin(math.pi * cyc / 0.35), 0) + np.where(cyc > 0.75, np.sin(math.pi * (cyc - 0.75) / 0.25), 0)
        height = height + 0.38 * np.sin(math.pi * air) - 0.18 * prep
        bend = math.radians(55) * prep
        for side in ("Left", "Right"):
            ang[:, I30[f"{side}Leg"], 0] = -bend
            ang[:, I30[f"{side}Shin"], 0] = 1.6 * bend
            ang[:, I30[f"{side}Foot"], 0] = -0.6 * bend
        ang[:, I30["LeftArm"], 2] = -lower + 1.4 * np.sin(math.pi * air)
        ang[:, I30["RightArm"], 2] = lower - 1.4 * np.sin(math.pi * air)
        back = (THIGH - SHIN * 0.8) * np.sin(bend)
    elif kind == "dance":
        f = 1.0 * jitter
        ph = 2 * math.pi * f * t + phase0
        ang[:, I30["Hips"], 2] = 0.12 * np.sin(ph)
        ang[:, I30["Spine2"], 2] = -0.18 * np.sin(ph)
        ang[:, I30["LeftArm"], 2] = -lower + 0.9 + 0.5 * np.sin(ph)
        ang[:, I30["RightArm"], 2] = lower - 0.9 + 0.5 * np.sin(ph)
        for side, s in (("Left", 1), ("Right", -1)):
            ang[:, I30[f"{side}Shin"], 0] = 0.25 * (1 + s * np.sin(ph)) / 2 + 0.05
        height = height - 0.03 * (1 - np.cos(2 * ph)) / 2
    else:  # idle: weight shift
        ph = 2 * math.pi * 0.2 * t + phase0
        ang[:, I30["Hips"], 2] = 0.03 * np.sin(ph)
        ang[:, I30["Spine1"], 2] = -0.03 * np.sin(ph)
        ang[:, I30["Head"], 1] = 0.25 * np.sin(0.5 * ph)
    if spec["wave"]:
        up = _ease(tl / 0.6)
        ang[:, I30["RightArm"], 2] = (1 - up) * ang[:, I30["RightArm"], 2] + up * math.radians(-55)
        ang[:, I30["RightArm"], 0] = (1 - up) * ang[:, I30["RightArm"], 0]
        ang[:, I30["RightForeArm"], 2] = up * (math.radians(-60) + math.radians(28) * np.sin(2 * math.pi * 2.0 * jitter * t))
        ang[:, I30["RightForeArm"], 1] = 0.0
        ang[:, I30["Head"], 2] = 0.05 * up
    turn_rate = spec["turn"] * math.radians(90 if kind in ("walk", "run") else 120) * jitter
    if spec["turn"] and kind == "idle":
        ph = 2 * math.pi * 1.2 * t
        ang[:, I30["LeftLeg"], 0] = -0.25 * np.clip(np.sin(ph), 0, None)
        ang[:, I30["RightLeg"], 0] = -0.25 * np.clip(-np.sin(ph), 0, None)
    return {"ang": ang, "speed": speed, "turn": np.full(T, turn_rate), "height": height, "back": back}


def generate(timeline: list[dict[str, Any]], seed: int = 0, *, fps: float = FPS, transition_s: float = 0.4) -> dict[str, np.ndarray]:
    """``timeline`` = [{"text", "duration"}] -> a Kimodo-style SOMA result on the 77-joint mock skeleton."""
    durations = [max(1.0 / fps, float(seg["duration"])) for seg in timeline]
    frames = [max(1, int(round(d * fps))) for d in durations]
    T = int(sum(frames))
    t = np.arange(T) / fps
    starts = np.cumsum([0] + frames[:-1]) / fps
    ends = starts + np.array(frames) / fps
    rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
    weights, params = [], []
    for k, seg in enumerate(timeline):
        spec = classify(seg.get("text", ""))
        tl = np.clip(t - starts[k], 0, None)
        params.append(_segment_params(spec, t, tl, rng))
        half = transition_s / 2 if len(timeline) > 1 else 0.0
        lo = _ease((t - (starts[k] - half)) / transition_s) if k > 0 and half else np.ones(T)
        hi = 1 - _ease((t - (ends[k] - half)) / transition_s) if k < len(timeline) - 1 and half else np.ones(T)
        weights.append(lo * hi)
    w = np.stack(weights)
    w = w / np.maximum(w.sum(0, keepdims=True), 1e-9)
    blend = {key: sum(w[k][(...,) + (None,) * (params[k][key].ndim - 1)] * params[k][key] for k in range(len(params)))
             for key in params[0]}
    heading0 = 0.0
    heading = heading0 + np.concatenate([[0.0], np.cumsum(blend["turn"][:-1]) / fps])
    fwd = np.stack([np.sin(heading), np.zeros(T), np.cos(heading)], -1)
    step = blend["speed"][:, None] * fwd / fps
    pos = np.concatenate([np.zeros((1, 3)), np.cumsum(step[:-1], 0)], 0)
    root = pos - blend["back"][:, None] * fwd
    root[:, 1] = HIPS_HEIGHT + blend["height"]
    ang = blend["ang"]
    ang[:, 0, 1] += heading
    local30 = angles_to_mats(ang)

    names, parents, offsets = skeleton77()
    J = len(names)
    local = np.tile(np.eye(3), (T, J, 1, 1))
    index = {n: i for i, n in enumerate(names)}
    for i, n in enumerate(NAMES30):
        if n in index and not n.endswith(("ThumbEnd", "MiddleEnd")):
            local[:, index[n]] = local30[:, i]
    # relaxed hands: every finger joint curled a little, constant over time (as Kimodo's expansion to 77 does)
    for n, i in index.items():
        if "Hand" in n and n not in ("LeftHand", "RightHand") and not n.endswith("End"):
            side = 1.0 if n.startswith("Left") else -1.0
            curl = 0.35 if "Thumb" not in n else 0.2
            if n.endswith("Meta"):
                curl = 0.05
            local[:, i] = _ry(np.full(T, -side * 0.1 * ("Thumb" in n))) @ _rz(np.full(T, -side * curl))
    glob, posed = fk(local, root, parents, offsets)
    # never below the ground: lift a frame whose lowest foot joint would sink under y = 0
    feet = [index[n] for n in ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase", "LeftToeEnd", "RightToeEnd")]
    lift = np.maximum(0.0, -posed[:, feet, 1].min(1))
    root = root + np.stack([np.zeros(T), lift, np.zeros(T)], -1)
    posed = posed + lift[:, None, None] * np.array([0, 1, 0])
    return {
        "local_rot_mats": local.astype(np.float32),
        "global_rot_mats": glob.astype(np.float32),
        "posed_joints": posed.astype(np.float32),
        "root_positions": root.astype(np.float32),
        "smooth_root_pos": root.astype(np.float32),
        "global_root_heading": np.stack([np.cos(heading), np.sin(heading)], -1).astype(np.float32),
        "segment_frames": np.array([[int(s * fps + 0.5), int(s * fps + 0.5) + n] for s, n in zip(starts, frames)], dtype=np.int32),
        "_skeleton": {"joint_names": names, "parents": parents, "neutral_joints": _neutral(parents, offsets).tolist(), "fps": fps},
    }


def _neutral(parents: list[int], offsets: np.ndarray) -> np.ndarray:
    out = np.zeros_like(offsets)
    for j, p in enumerate(parents):
        out[j] = offsets[j] if p < 0 else out[p] + offsets[j]
    return out
