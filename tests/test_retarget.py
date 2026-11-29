"""The retarget service: SOMA motion onto a rigged GLB's own bones.

Everything is built here by hand: a small humanoid GLB with a skin (a 5-bone spine, clavicles, finger
and head end bones nobody maps, every bone with a random rest rotation, all under an ``Armature`` node
turned 90° with a 0.01 scale, like Blender/Mixamo exports), a core-bonemap for it, and SOMA motions
made from ``default_soma_rest()``.

Three layers: the solver and the baked GLB on their own; the job through the REST API (mock mode);
the live session over the WebSocket.
"""

from __future__ import annotations

import io
import json
import math
import os
import struct
import tempfile
import time

import numpy as np
import pytest

from chs_server.motion import formats as F
from chs_server.retarget import bake as B
from chs_server.retarget import glbio, solve

LOCAL = ("127.0.0.1", 50000)


# ---------------------------------------------------------------------------- test assets


def _q(axis, angle) -> np.ndarray:
    return solve.qaxis(np.asarray(axis, float), np.asarray(angle, float))


def soma_world() -> dict[str, np.ndarray]:
    pos, rot = F.default_soma_rest()
    wp, _ = F.rest_world(pos, rot)
    return {n: wp[i].astype(np.float64) for i, n in enumerate(F.SOMA30_JOINTS)}


def character_layout(scale: float = 1.0, a_pose_deg: float = 0.0) -> list[tuple[str, str | None, np.ndarray]]:
    """(bone, parent, world rest position): SOMA's proportions times ``scale``, with a 5-bone spine,
    clavicles, end bones, and optionally the arms dropped ``a_pose_deg`` below horizontal."""
    W = {k: v * scale for k, v in soma_world().items()}

    def lerp(a, b, t):
        return W[a] * (1 - t) + W[b] * t

    bones = [("root", None, np.zeros(3)), ("hips", "root", W["Hips"]),
             ("spine01", "hips", W["Spine1"]), ("spine02", "spine01", lerp("Spine1", "Spine2", 0.5)),
             ("spine03", "spine02", W["Spine2"]), ("spine04", "spine03", W["Chest"]),
             ("spine05", "spine04", lerp("Chest", "Neck1", 0.5)),
             ("neck", "spine05", W["Neck1"]), ("head", "neck", W["Head"]), ("head_end", "head", W["Head"] + [0, 0.2 * scale, 0])]
    for s, S in (("l", "Left"), ("r", "Right")):
        arm = [(f"{s}_clavicle", "spine05", W[f"{S}Shoulder"]), (f"{s}_upperarm", f"{s}_clavicle", W[f"{S}Arm"]),
               (f"{s}_forearm", f"{s}_upperarm", W[f"{S}ForeArm"]), (f"{s}_hand", f"{s}_forearm", W[f"{S}Hand"]),
               (f"{s}_finger", f"{s}_hand", W[f"{S}HandMiddleEnd"])]
        if a_pose_deg:
            pivot = W[f"{S}Arm"]
            q = _q((0, 0, 1), (-1 if s == "l" else 1) * math.radians(a_pose_deg))
            arm = [(n, p, x if i < 2 else pivot + solve.qrot(q, x - pivot)) for i, (n, p, x) in enumerate(arm)]
        bones += arm
        bones += [(f"{s}_thigh", "hips", W[f"{S}Leg"]), (f"{s}_calf", f"{s}_thigh", W[f"{S}Shin"]),
                  (f"{s}_foot", f"{s}_calf", W[f"{S}Foot"]), (f"{s}_toe", f"{s}_foot", W[f"{S}ToeBase"])]
    return bones


def bonemap_doc(ratio: float = 1.0, *, shared_neck: bool = False) -> dict:
    m = {"Hips": ["hips"], "Spine1": ["spine01", "spine02"], "Spine2": ["spine03"], "Chest": ["spine04", "spine05"],
         "Neck1": ["neck"], "Head": ["head"]}
    if shared_neck:
        m["Neck2"] = ["neck"]  # two SOMA joints on one bone: they compose
    for s, S in (("l", "Left"), ("r", "Right")):
        m.update({f"{S}Shoulder": [f"{s}_clavicle"], f"{S}Arm": [f"{s}_upperarm"], f"{S}ForeArm": [f"{s}_forearm"],
                  f"{S}Hand": [f"{s}_hand"], f"{S}Leg": [f"{s}_thigh"], f"{S}Shin": [f"{s}_calf"],
                  f"{S}Foot": [f"{s}_foot"], f"{S}ToeBase": [f"{s}_toe"]})
    unmapped = [j for j in F.SOMA30_JOINTS if j not in m]
    W = soma_world()
    soma_leg = float(np.mean([np.linalg.norm(W[f] - W["Hips"]) for f in ("LeftFoot", "RightFoot")]))
    return {"format": "core-bonemap", "version": 1, "skeleton": "soma30", "skeleton_hash": "test-hash", "map": m,
            "unmapped": unmapped, "rest": {"pose": "T", "arm_angle_deg": 0.0},
            "scale": {"leg_length": soma_leg * ratio, "soma_leg_length": soma_leg, "ratio": ratio}, "up": "+Y", "forward": "+Z",
            "is_humanoid": True, "confidence": 1.0, "notes": [], "source": {"glb": "test"}}


class _Bin:
    def __init__(self) -> None:
        self.bin = bytearray()
        self.views: list[dict] = []
        self.accs: list[dict] = []

    def acc(self, arr: np.ndarray, kind: str, ct: int = 5126, minmax: bool = False) -> int:
        arr = np.ascontiguousarray(arr)
        self.bin += b"\0" * (-len(self.bin) % 4)
        self.views.append({"buffer": 0, "byteOffset": len(self.bin), "byteLength": arr.nbytes})
        self.bin += arr.tobytes()
        a = {"bufferView": len(self.views) - 1, "componentType": ct, "count": len(arr), "type": kind}
        if minmax:
            a["min"] = arr.reshape(len(arr), -1).min(0).tolist()
            a["max"] = arr.reshape(len(arr), -1).max(0).tolist()
        self.accs.append(a)
        return len(self.accs) - 1


def _qmat(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def character_glb(bones=None, *, seed: int = 0, armature: bool = True, clip: bool = True) -> bytes:
    """A skinned GLB of ``bones``: random rest rotations (world positions kept), under an Armature
    node with a 90° turn and a 0.01 scale, a tiny mesh weighted to the bones and one "Idle" clip."""
    bones = bones or character_layout()
    rng = np.random.default_rng(seed)
    idx = {b[0]: i for i, b in enumerate(bones)}
    P = np.array([b[2] for b in bones], float)
    par = [idx[b[1]] if b[1] else -1 for b in bones]
    Wr = [np.array([0, 0, 0, 1.0])] + [_q(rng.normal(size=3), rng.uniform(0, 2.5)) for _ in bones[1:]]
    arm_q, arm_s = (_q((1, 0, 0), math.pi / 2), 0.01) if armature else (np.array([0, 0, 0, 1.0]), 1.0)
    nodes = []
    for i, (name, _, x) in enumerate(bones):
        pq = arm_q if par[i] < 0 else Wr[par[i]]
        pp = np.zeros(3) if par[i] < 0 else P[par[i]]
        lr = solve.qmul(solve.qconj(pq), Wr[i])
        lt = solve.qrot(solve.qconj(pq), x - pp) / arm_s
        nodes.append({"name": name, "rotation": [float(v) for v in lr], "translation": [float(v) for v in lt]})
    for i, p in enumerate(par):
        if p >= 0:
            nodes[p].setdefault("children", []).append(i)
    b = _Bin()
    V, Jn, I = [], [], []
    for i in range(len(bones)):
        V += [P[i], P[i] + [0.02, 0, 0], P[i] + [0, 0.02, 0]]
        Jn += [[i, 0, 0, 0]] * 3
        I += [3 * i, 3 * i + 1, 3 * i + 2]
    attrs = {"POSITION": b.acc(np.array(V, np.float32), "VEC3", minmax=True),
             "JOINTS_0": b.acc(np.array(Jn, np.uint8), "VEC4", ct=5121),
             "WEIGHTS_0": b.acc(np.tile(np.array([[1, 0, 0, 0]], np.float32), (len(V), 1)), "VEC4")}
    ia = b.acc(np.array(I, np.uint16), "SCALAR", ct=5123)
    ibm = []
    for i in range(len(bones)):
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = _qmat(Wr[i]) * arm_s, P[i]
        ibm.append(np.linalg.inv(M).T.reshape(16))
    ib = b.acc(np.array(ibm, np.float32), "MAT4")
    nodes.append({"name": "Body", "mesh": 0, "skin": 0})
    nodes.append({"name": "Armature", "rotation": [float(v) for v in arm_q], "scale": [arm_s] * 3,
                  "children": [i for i, p in enumerate(par) if p < 0]})
    gltf = {"asset": {"version": "2.0", "generator": "retarget test"}, "scene": 0,
            "scenes": [{"nodes": [len(nodes) - 1, len(nodes) - 2]}], "nodes": nodes,
            "meshes": [{"name": "Body", "primitives": [{"attributes": attrs, "indices": ia}]}],
            "skins": [{"joints": list(range(len(bones))), "inverseBindMatrices": ib, "skeleton": 0}]}
    if clip:
        t = b.acc(np.array([[0], [1]], np.float32), "SCALAR", minmax=True)
        r = b.acc(np.array([nodes[1]["rotation"]] * 2, np.float32), "VEC4")
        gltf["animations"] = [{"name": "Idle", "samplers": [{"input": t, "output": r}],
                               "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}]}]
    gltf["bufferViews"], gltf["accessors"], gltf["buffers"] = b.views, b.accs, [{"byteLength": len(b.bin)}]
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    bn = bytes(b.bin) + b"\0" * (-len(b.bin) % 4)
    return (struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(bn)) + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(bn), 0x004E4942) + bn)


def rest_motion(T: int = 3, fps: float = 30.0) -> F.Motion:
    pos, rot = F.default_soma_rest()
    return F.soma_motion(np.tile(rot, (T, 1, 1)), np.tile(pos[0], (T, 1)), fps)


def walk_motion(T: int = 90, fps: float = 30.0) -> F.Motion:
    """1 m/s forward with swinging legs and a raised left arm; contacts on the stance foot. The legs
    don't match the travel, so without IK the planted foot slides."""
    pos, rot = F.default_soma_rest()
    t = np.arange(T) / fps
    lr = np.tile(rot, (T, 1, 1)).astype(np.float64)
    rp = np.tile(pos[0], (T, 1)).astype(np.float64)
    rp[:, 2] += t
    rp[:, 1] += 0.02 * np.sin(4 * math.pi * t)
    ph = 2 * math.pi * t
    x = np.tile([1.0, 0, 0], (T, 1))
    for side, sg in (("Left", 1), ("Right", -1)):
        lr[:, F.SOMA30_INDEX[side + "Leg"]] = _q(x, -0.35 * sg * np.sin(ph))
        lr[:, F.SOMA30_INDEX[side + "Shin"]] = _q(x, np.maximum(0, 0.5 * np.sin(ph + (0 if sg > 0 else math.pi))))
    lr[:, F.SOMA30_INDEX["LeftArm"]] = _q(np.tile([0, 0, 1.0], (T, 1)), np.linspace(0, 1.2, T))
    c = np.zeros((T, 4))
    c[:, 0] = c[:, 1] = np.cos(ph) > 0
    c[:, 2] = c[:, 3] = np.cos(ph) < 0
    return F.soma_motion(lr.astype(np.float32), rp.astype(np.float32), fps, foot_contacts=c.astype(np.float32))


def make(glb_bytes=None, bm=None, **kw):
    g = glbio.read_glb(glb_bytes or character_glb())
    bm = bm or bonemap_doc()
    sk = glbio.skeleton_from_glb(g, {b for bs in bm["map"].values() for b in bs})
    pos, rot = F.default_soma_rest()
    return g, sk, solve.Retargeter(sk, bm, pos, rot, **kw)


def world(sk, rt, hips_t, local_rot):
    lt = np.broadcast_to(sk.rest_t, local_rot.shape[:-2] + (len(sk), 3)).copy()
    lt[..., rt.hips, :] = hips_t
    return sk.fk(local_rot, lt)


def direction(wp, sk, a, b):
    d = wp[..., sk.index[b], :] - wp[..., sk.index[a], :]
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------- the solver


def test_skeleton_reads_bones_through_the_armature():
    g, sk, rt = make()
    assert sk.names[0] == "root" and len(sk) == len(character_layout())
    _, ws, wp = sk.fk(sk.rest_r)
    want = {n: x for n, _, x in character_layout()}
    for i, n in enumerate(sk.names):
        assert np.allclose(wp[i], want[n], atol=1e-6), n
    assert np.allclose(ws, 0.01)
    assert rt.hips == sk.index["hips"] and set(rt.unmapped) == {"root", "head_end", "l_finger", "r_finger"}


def test_rest_motion_gives_the_rest_pose():
    _, sk, rt = make()
    m = rest_motion()
    hips_t, L = rt.solve_clip(m)
    assert L.shape == (3, len(sk), 4) and hips_t.shape == (3, 3)
    assert np.degrees(solve.qangle(L, sk.rest_r[None])).max() < 1e-3
    assert np.allclose(hips_t, sk.rest_t[rt.hips], atol=1e-4)  # in the armature's centimetres


def test_an_arm_rotation_points_the_characters_arm_the_same_way():
    _, sk, rt = make()
    m = rest_motion(T=1)
    q = _q((0, 1, 0), -math.pi / 2)  # left arm (+X) swung to point forward (+Z)
    m.local_rot[0, F.SOMA30_INDEX["LeftArm"]] = q
    m.local_rot[0, F.SOMA30_INDEX["RightForeArm"]] = _q((0, 0, 1), -0.8)
    soma_p, _ = F.fk_world(m)
    hips_t, L = rt.solve_clip(m)
    _, _, wp = world(sk, rt, hips_t, L)
    for (sa, sb), (ca, cb) in {("LeftArm", "LeftForeArm"): ("l_upperarm", "l_forearm"),
                               ("LeftForeArm", "LeftHand"): ("l_forearm", "l_hand"),
                               ("RightForeArm", "RightHand"): ("r_forearm", "r_hand")}.items():
        d = soma_p[0, F.SOMA30_INDEX[sb]] - soma_p[0, F.SOMA30_INDEX[sa]]
        assert np.allclose(direction(wp[0], sk, ca, cb), d / np.linalg.norm(d), atol=1e-5), ca
    assert np.allclose(direction(wp[0], sk, "l_upperarm", "l_forearm"), [0, 0, 1], atol=1e-5)


def test_an_a_posed_character_gets_somas_arm_directions():
    _, sk, rt = make(character_glb(character_layout(a_pose_deg=40), seed=5))
    assert rt.summary()["rest_correction_deg"]["l_upperarm"] == pytest.approx(40, abs=0.1)
    assert "spine01" not in rt.summary()["rest_correction_deg"]  # the spine keeps its own posture
    hips_t, L = rt.solve_clip(rest_motion(T=1))
    _, _, wp = world(sk, rt, hips_t, L)
    assert np.allclose(direction(wp[0], sk, "l_upperarm", "l_forearm"), [1, 0, 0], atol=1e-5)
    assert np.allclose(direction(wp[0], sk, "r_forearm", "r_hand"), [-1, 0, 0], atol=1e-5)


def test_a_joint_spreads_over_its_bones_and_shared_bones_compose():
    _, sk, rt = make(bm=bonemap_doc(shared_neck=True))
    m = rest_motion(T=1)
    m.local_rot[0, F.SOMA30_INDEX["Spine1"]] = _q((1, 0, 0), math.radians(30))
    m.local_rot[0, F.SOMA30_INDEX["Neck1"]] = _q((1, 0, 0), math.radians(10))
    m.local_rot[0, F.SOMA30_INDEX["Neck2"]] = _q((1, 0, 0), math.radians(20))
    hips_t, L = rt.solve_clip(m)
    ang = {n: math.degrees(float(solve.qangle(L[0, sk.index[n]], sk.rest_r[sk.index[n]]))) for n in sk.names}
    assert ang["spine01"] == pytest.approx(15, abs=1e-3) and ang["spine02"] == pytest.approx(15, abs=1e-3)
    assert ang["spine03"] < 1e-3 and ang["spine04"] < 1e-3
    assert ang["neck"] == pytest.approx(30, abs=1e-3)  # Neck1 + Neck2
    soma_wq = F.fk_world(m)[1][0]
    _, _, wp = world(sk, rt, hips_t, L)
    wq, _, _ = world(sk, rt, hips_t, L)
    # the chest ends up turned exactly as SOMA's chest
    chest_delta = solve.qmul(wq[0, sk.index["spine04"]], solve.qconj(rt.rest_wq[sk.index["spine04"]]))
    assert math.degrees(float(solve.qangle(chest_delta, soma_wq[F.SOMA30_INDEX["Chest"]]))) < 1e-3


def test_root_motion_is_scaled_by_the_bonemap_ratio():
    _, sk, rt = make(character_glb(character_layout(scale=1.2), seed=2), bonemap_doc(ratio=1.2))
    m = rest_motion(T=2)
    m.root_pos[1] += [0.5, -0.1, 1.0]
    hips_t, L = rt.solve_clip(m)
    _, _, wp = world(sk, rt, hips_t, L)
    h = sk.index["hips"]
    assert np.allclose(wp[0, h], soma_world()["Hips"] * 1.2, atol=1e-5)
    assert np.allclose(wp[1, h] - wp[0, h], [0.6, -0.12, 1.2], atol=1e-5)


def test_foot_ik_pins_planted_feet():
    _, sk, rt = make()
    m = walk_motion()
    rep_off, rep_on = {}, {}
    _, L0 = rt.solve_clip(m, foot_ik=False, report=rep_off)
    hips_t, L1 = rt.solve_clip(m, foot_ik=True, report=rep_on)
    before, after = rep_on["foot_slide_m"]["before"], rep_on["foot_slide_m"]["after"]
    assert before == rep_off["foot_slide_m"]["after"] and before > 0.5
    assert after < 0.35 * before
    # only legs change; the foot keeps its world rotation
    changed = {sk.names[i] for i in range(len(sk)) if solve.qangle(L0[:, i], L1[:, i]).max() > 1e-6}
    assert changed <= {"l_thigh", "l_calf", "l_foot", "r_thigh", "r_calf", "r_foot"} and changed
    wq0, _, _ = world(sk, rt, hips_t, L0)
    wq1, _, _ = world(sk, rt, hips_t, L1)
    assert np.degrees(solve.qangle(wq0[:, sk.index["l_foot"]], wq1[:, sk.index["l_foot"]])).max() < 1e-3


def test_live_frames_match_the_clip():
    _, sk, rt = make()
    m = walk_motion(T=40)
    hips_t, L = rt.solve_clip(m, foot_ik=False)
    for t in (0, 17, 39):
        h, l = rt.solve(m.local_rot[t], m.root_pos[t], m.foot_contacts[t])
        assert np.allclose(h, hips_t[t], atol=1e-6) and np.degrees(solve.qangle(l, L[t])).max() < 1e-4
    # streaming with IK: the same pins as the batch solve
    rt_ik = make()[2]
    ik = solve.FootIK(release_frames=max(1, round(0.2 * m.fps)))
    _, Lb = rt_ik.solve_clip(m, foot_ik=True)
    for t in range(m.num_frames):
        _, l = rt_ik.solve(m.local_rot[t], m.root_pos[t], m.foot_contacts[t], ik=ik)
        assert np.degrees(solve.qangle(l, Lb[t])).max() < 1e-3, t


def test_a_bonemap_for_another_rig_is_refused():
    bm = bonemap_doc()
    bm["map"] = {"Hips": ["mixamorig:Hips"], "Spine1": ["mixamorig:Spine"]}
    with pytest.raises(solve.RetargetError, match="none of the bone map's bones"):
        make(bm=bm)


# ---------------------------------------------------------------------------- the baked GLB


def three_eval(data: bytes, clip: str, t: float) -> dict[str, np.ndarray]:
    """What three.js's AnimationMixer shows at time ``t``: each channel sampled LINEAR (slerp for
    rotations), node TRS replaced, then world positions through the whole node tree."""
    g = glbio.read_glb(data)
    gltf = g.gltf
    nodes = [dict(n) for n in gltf["nodes"]]
    anim = next(a for a in gltf["animations"] if a["name"] == clip)
    for ch in anim["channels"]:
        s = anim["samplers"][ch["sampler"]]
        times = g.accessor(s["input"]).reshape(-1).astype(np.float64)
        vals = g.accessor(s["output"]).astype(np.float64)
        i = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 1))
        j = min(i + 1, len(times) - 1)
        w = 0.0 if j == i else (t - times[i]) / (times[j] - times[i])
        path = ch["target"]["path"]
        v = solve.qslerp(vals[i], vals[j], w) if path == "rotation" else vals[i] * (1 - w) + vals[j] * w
        nodes[ch["target"]["node"]][path] = v.tolist()
    parent = glbio.node_parents({"nodes": nodes})
    out: dict[str, np.ndarray] = {}

    def wm(i):
        M = glbio.local_matrix(nodes[i])
        return wm(parent[i]) @ M if parent[i] >= 0 else M

    for i, n in enumerate(nodes):
        out[n.get("name")] = wm(i)[:3, 3]
    return out


def test_baked_glb_is_valid_and_plays_what_the_solver_solved():
    src = character_glb()
    g, sk, rt = make(src)
    m = walk_motion(T=31)
    hips_t, L = rt.solve_clip(m)
    data, info = B.bake(g, sk, fps=30, local_rot=L, bones=rt.animated, hips=rt.hips, hips_t=hips_t, clip_name="Walk")
    out = glbio.read_glb(data)
    gltf = out.gltf
    # the container: lengths, alignment, accessors in range
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert (magic, version, length) == (0x46546C67, 2, len(data))
    jlen = struct.unpack_from("<I", data, 12)[0]
    blen = struct.unpack_from("<I", data, 20 + jlen)[0]
    assert jlen % 4 == 0 and blen % 4 == 0 and gltf["buffers"][0]["byteLength"] == len(out.bin) == blen
    for bv in gltf["bufferViews"]:
        assert bv["byteOffset"] + bv["byteLength"] <= len(out.bin)
    for a in gltf["accessors"]:
        bv = gltf["bufferViews"][a["bufferView"]]
        size = {5126: 4, 5125: 4, 5123: 2, 5121: 1}[a["componentType"]] * glbio.WIDTH[a["type"]]
        assert a.get("byteOffset", 0) + size * a["count"] <= bv["byteLength"]
        if a["componentType"] == 5126:
            assert (bv["byteOffset"] + a.get("byteOffset", 0)) % 4 == 0
    # the old bytes are untouched, the Idle clip is still there and the new one is last
    old = glbio.read_glb(src)
    assert bytes(out.bin[: len(old.bin)]) == bytes(old.bin)
    assert [a["name"] for a in gltf["animations"]] == ["Idle", "Walk"] and info["animation"] == 1
    walk = gltf["animations"][1]
    paths = {(c["target"]["node"], c["target"]["path"]) for c in walk["channels"]}
    assert (sk.nodes[rt.hips], "translation") in paths and len(paths) == len(rt.animated) + 1
    for s in walk["samplers"]:
        assert s["interpolation"] == "LINEAR"
        a = gltf["accessors"][s["input"]]
        assert a["count"] == 31 and a["min"] == [0.0] and a["max"][0] == pytest.approx(1.0)
    # three.js at the first and last frame = the solver's own forward kinematics
    _, _, wp = world(sk, rt, hips_t, L)
    for t, frame in ((0.0, 0), (1.0, 30), (0.5, 15)):
        shown = three_eval(data, "Walk", t)
        for i, n in enumerate(sk.names):
            assert np.allclose(shown[n], wp[frame, i], atol=2e-4), (t, n)


def test_bake_can_replace_existing_clips_and_loop():
    g, sk, rt = make()
    m = walk_motion(T=60)
    hips_t, L = rt.solve_clip(m)
    data, info = B.bake(g, sk, fps=30, local_rot=L, bones=rt.animated, hips=rt.hips, hips_t=None, clip_name="Walk",
                        keep_existing_clips=False)
    gltf = glbio.read_glb(data).gltf
    assert [a["name"] for a in gltf["animations"]] == ["Walk"] and info["dropped_clips"] == ["Idle"]
    assert all(c["target"]["path"] == "rotation" for c in gltf["animations"][0]["channels"])
    # baking under the same name again replaces that clip
    again, info2 = B.bake(glbio.read_glb(data), sk, fps=30, local_rot=L, bones=rt.animated, hips=rt.hips, hips_t=hips_t,
                          clip_name="Walk")
    assert [a["name"] for a in glbio.read_glb(again).gltf["animations"]] == ["Walk"]
    ht2, L2 = B.loop_crossfade(hips_t, L, 10)
    assert len(L2) == 50
    # the last frame of the loop leads into the first as smoothly as any two neighbours
    step = solve.qangle(L2[1:], L2[:-1]).max()
    assert solve.qangle(L2[0], L2[-1]).max() <= step * 1.5 + 1e-6


def test_core_retarget_end_to_end(tmp_path):
    from chs_server.retarget import core

    (tmp_path / "m.npz").write_bytes(F.motion_bytes(walk_motion(T=61, fps=60)))
    data, rep = core.retarget(character_glb(), bonemap_doc(shared_neck=True), tmp_path / "m.npz", clip_name="Walk", fps=30,
                              root_motion=False, loop_crossfade_s=0.2)
    assert rep["clip"]["source_fps"] == 60 and rep["clip"]["frames"] == 31 - 6 and rep["clip"]["loop_crossfade_frames"] == 6
    assert rep["animations"] == ["Idle", "Walk"] and rep["hips"] == "hips" and "root" in rep["unmapped"]
    assert rep["foot_slide_m"]["after"] <= rep["foot_slide_m"]["before"]
    assert rep["mapped"]["neck"] == "Neck2"  # Neck1 and Neck2 share the bone: the deeper joint drives it
    assert rep["scale"]["source"].startswith("bonemap leg_length")
    # in place: the hips never leave the spot across the ground
    shown0, shown1 = three_eval(data, "Walk", 0.0), three_eval(data, "Walk", 0.8)
    assert abs(shown1["hips"][2] - shown0["hips"][2]) < 1e-4 and abs(shown1["hips"][0] - shown0["hips"][0]) < 1e-4
    with pytest.raises(solve.RetargetError, match="bone map"):
        core.retarget(character_glb(), {"format": "nope"}, tmp_path / "m.npz")


# ---------------------------------------------------------------------------- the service, mock mode


def make_client(**env: str):
    from fastapi.testclient import TestClient

    os.environ.update({
        "CHS_MOCK": "true", "CHS_API_KEY": "", "CHS_ADMIN_KEY": "", "CHS_AMARAN_ENABLED": "false",
        "CHS_HA_ENABLED": "false", "CHS_STORE_ENABLED": "false", "CHS_CLEF_ENABLED": "false",
        "CHS_TRACK_ENABLED": "false", "CHS_IMAGE_ENABLED": "false", "CHS_MESH_ENABLED": "false",
        "CHS_RIG_ENABLED": "false", "CHS_BONEMAP_ENABLED": "false", "CHS_KIMODO_ENABLED": "false",
        "CHS_MOTIONBRICKS_ENABLED": "false", "CHS_RETARGET_ENABLED": "true",
        "CHS_DATA_DIR": tempfile.mkdtemp(prefix="clefserver-test-"), **env,
    })
    from chs_server.config import get_settings

    get_settings.cache_clear()
    from chs_server.main import app

    return TestClient(app, client=LOCAL)


@pytest.fixture
def _restore_env():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def wait_running(tc, timeout: float = 20) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = tc.get("/v1/services/retarget").json()
        if s["state"] == "running":
            return s
        time.sleep(0.05)
    raise AssertionError(f"retarget never started: {s}")


def wait_job(tc, job_id: str, timeout: float = 30) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = tc.get(f"/v1/retarget/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} didn't finish: {job}")


@pytest.fixture
def tc(_restore_env):
    with make_client() as client:
        wait_running(client)
        yield client


def data_url(data: bytes, media: str) -> str:
    import base64

    return f"data:{media};base64," + base64.b64encode(data).decode()


def test_service_listed_with_its_page_and_schema(tc):
    s = tc.get("/v1/services/retarget").json()
    assert s["name"] == "Retarget" and s["ui"] == "/ui/retarget" and s["health"] == "ok"
    assert tc.get("/ui/retarget").status_code == 200
    schema = tc.get("/v1/retarget/schema").json()
    assert set(schema["file_inputs"]) == {"glb", "bonemap", "motion"} and schema["live"] is True
    assert schema["stages"] == ["read", "solve", "bake"] and schema["main_file"] == "animated.glb"


def test_form_job_bakes_the_clip(tc):
    files = {"glb": ("hero.glb", character_glb(), "model/gltf-binary"),
             "bonemap": ("hero.bonemap.json", json.dumps(bonemap_doc()).encode(), "application/json"),
             "motion": ("walk.npz", F.motion_bytes(walk_motion(T=45)), "application/octet-stream")}
    r = tc.post("/v1/retarget/jobs/form", files=files, data={"params": json.dumps({"clip_name": "Walk", "fps": 30})})
    assert r.status_code == 202, r.text
    job = wait_job(tc, r.json()["id"])
    assert job["status"] == "done", job
    assert set(job["urls"]) == {"animated.glb", "report.json"} and job["params"]["foot_ik"] is True
    assert job["stats"]["frames"] == 45 and job["stats"]["hips"] == "hips" and job["stats"]["animations"] == ["Idle", "Walk"]
    glb = tc.get(job["urls"]["animated.glb"])
    assert glb.headers["content-type"] == "model/gltf-binary"
    assert [a["name"] for a in glbio.read_glb(glb.content).gltf["animations"]] == ["Idle", "Walk"]
    rep = tc.get(job["urls"]["report.json"]).json()
    assert rep["format"] == "core-retarget-report" and rep["foot_slide_m"]["after"] < rep["foot_slide_m"]["before"]
    assert rep["scale"]["ratio"] == 1.0 and "l_finger" in rep["unmapped"] and rep["mapped"]["spine02"] == "Spine1"

    # chain: this job's GLB (core://) gets a second clip, in place, from JSON params with data: URLs
    r2 = tc.post("/v1/retarget/jobs", json={"glb": job["uris"]["animated.glb"], "bonemap": data_url(json.dumps(bonemap_doc()).encode(), "application/json"),
                                            "motion": data_url(F.motion_bytes(walk_motion(T=20)), "application/octet-stream"),
                                            "clip_name": "Jog", "root_motion": False, "foot_ik": False})
    assert r2.status_code == 202, r2.text
    job2 = wait_job(tc, r2.json()["id"])
    assert job2["status"] == "done", job2
    # the data: URL isn't kept in job.json: params point at the job's own resolved copy instead
    assert job2["params"]["bonemap"].startswith("core://retarget/jobs/") and "/in/" in job2["params"]["bonemap"]
    assert job2["stats"]["animations"] == ["Idle", "Walk", "Jog"]
    g = tc.post("/v1/retarget/generate", json={"glb": job["uris"]["animated.glb"], "bonemap": data_url(json.dumps(bonemap_doc()).encode(), "application/json"),
                                               "motion": data_url(F.motion_bytes(rest_motion()), "application/octet-stream"),
                                               "keep_existing_clips": False, "clip_name": "Rest"})
    assert g.status_code == 200 and [a["name"] for a in glbio.read_glb(g.content).gltf["animations"]] == ["Rest"]


def test_bad_inputs_are_refused_at_submit(tc):
    good = {"glb": data_url(character_glb(), "model/gltf-binary"),
            "bonemap": data_url(json.dumps(bonemap_doc()).encode(), "application/json"),
            "motion": data_url(F.motion_bytes(rest_motion()), "application/octet-stream")}
    r = tc.post("/v1/retarget/jobs", json={**good, "bonemap": data_url(b'{"format": "core-bonemap", "version": 7}', "application/json")})
    assert r.status_code == 400 and "bone map" in r.json()["error"]["message"]
    r = tc.post("/v1/retarget/jobs", json={**good, "glb": data_url(b"not a glb at all, sorry", "model/gltf-binary")})
    assert r.status_code == 400 and "GLB" in r.json()["error"]["message"]
    r = tc.post("/v1/retarget/jobs", json={**good, "motion": data_url(b"PK nope", "application/octet-stream")})
    assert r.status_code == 400 and "motion" in r.json()["error"]["message"]
    r = tc.post("/v1/retarget/jobs", json={**good, "fps": 0})
    assert r.status_code == 400
    r = tc.post("/v1/retarget/jobs", json={k: v for k, v in good.items() if k != "motion"})
    assert r.status_code == 400 and "motion is missing" in r.json()["error"]["message"]


def _frame(m: F.Motion, t: int) -> bytes:
    return np.concatenate([m.root_pos[t], m.local_rot[t].reshape(-1), m.foot_contacts[t]]).astype("<f4").tobytes()


def test_live_session_round_trip(_restore_env):
    with make_client(CHS_RETARGET_MAX_LIVE_SESSIONS="1") as tc:
        wait_running(tc)
        glb, bm = character_glb(), bonemap_doc()
        _, sk, rt = make(glb, bm)
        m = walk_motion(T=12)
        hips_b, Lb = rt.solve_clip(m, foot_ik=True)
        with tc.websocket_connect("/v1/retarget/ws") as ws:
            ws.send_json({"op": "open", "id": 1, "glb": data_url(glb, "model/gltf-binary"),
                          "bonemap": data_url(json.dumps(bm).encode(), "application/json"), "fps": 30})
            opened = ws.receive_json()
            assert opened["event"] == "opened" and opened["ref"] == 1, opened
            assert opened["bones"] == sk.names and opened["hips"] == "hips" and opened["in_floats"] == 127
            n = len(opened["bones"])
            assert opened["out_floats"] == 3 + 4 * n
            for t in range(m.num_frames):
                ws.send_bytes(_frame(m, t))
                out = np.frombuffer(ws.receive_bytes(), dtype="<f4")
                assert out.shape == (3 + 4 * n,)
                assert np.allclose(out[:3], hips_b[t], atol=1e-3)
                assert np.degrees(solve.qangle(out[3:].reshape(n, 4).astype(np.float64), Lb[t])).max() < 0.05, t
            ws.send_bytes(b"\0" * 12)  # a wrong-sized frame: an error, the session stays open
            err = ws.receive_json()
            assert err["event"] == "error" and "127 float32" in err["error"]["message"]
            ws.send_json({"op": "stats", "id": 2})
            assert ws.receive_json()["frames"] == m.num_frames
            # a second socket can't open a session past the limit
            with tc.websocket_connect("/v1/retarget/ws") as ws2:
                ws2.send_json({"op": "open", "glb": data_url(glb, "model/gltf-binary"),
                               "bonemap": data_url(json.dumps(bm).encode(), "application/json")})
                assert ws2.receive_json()["error"]["code"] == "too_many_sessions"
            assert tc.get("/v1/retarget/status").json()["live"]["sessions"] == 1
            ws.send_json({"op": "close", "id": 3})
            assert ws.receive_json()["event"] == "closed"
        assert tc.get("/v1/retarget/status").json()["live"]["sessions"] == 0


# ---------------------------------------------------------------------------- review follow-ups


def _edit_glb(data: bytes, edit) -> bytes:
    g = glbio.read_glb(data)
    edit(g.gltf)
    return g.to_bytes()


def test_a_character_facing_minus_z():
    layout = [(n, p, np.array([-x[0], x[1], -x[2]])) for n, p, x in character_layout()]  # turned round: left at -X
    bm = bonemap_doc()
    bm["forward"] = "-Z"
    _, sk, rt = make(character_glb(layout, seed=6), bm)
    m = walk_motion(T=30)
    m.local_rot[:, F.SOMA30_INDEX["LeftArm"]] = _q(np.tile([0, 1, 0.0], (30, 1)), np.full(30, -math.pi / 2))  # arm forward
    hips_t, L = rt.solve_clip(m)
    _, _, wp = world(sk, rt, hips_t, L)
    assert np.allclose(direction(wp[0], sk, "l_upperarm", "l_forearm"), [0, 0, -1], atol=1e-5)  # its forward is -Z
    travel = wp[-1, sk.index["hips"]] - wp[0, sk.index["hips"]]
    assert travel[2] < -0.9 and abs(travel[0]) < 1e-5


def test_root_travel_is_scaled_against_the_motions_own_rest():
    """A motion whose SOMA is 1.25× the default: the character (default size) travels 1/1.25 as far."""
    _, sk, rt_default = make()
    pos, rot = F.default_soma_rest()
    big = pos * 1.25
    T = 2
    root = np.tile(big[0], (T, 1)).astype(np.float32)
    root[1, 2] += 1.0
    m = F.soma_motion(np.tile(rot, (T, 1, 1)), root, 30.0, rest_local_pos=big)
    g, sk, _ = make()
    rt = solve.Retargeter(sk, bonemap_doc(), m.rest_local_pos, m.rest_local_rot)
    assert rt.ratio == pytest.approx(1 / 1.25, rel=1e-4) and rt.ratio_source.startswith("bonemap leg_length")
    hips_t, L = rt.solve_clip(m)
    _, _, wp = world(sk, rt, hips_t, L)
    h = sk.index["hips"]
    assert np.allclose(wp[1, h] - wp[0, h], [0, 0, 0.8], atol=1e-4)
    assert np.allclose(wp[0, h], soma_world()["Hips"], atol=1e-4)  # starts at its own rest height, not SOMA's
    # without a leg_length the bone map's ratio is used, and the summary says so
    bm = bonemap_doc()
    del bm["scale"]["leg_length"]
    rt2 = solve.Retargeter(sk, bm, m.rest_local_pos, m.rest_local_rot)
    assert rt2.ratio == 1.0 and rt2.summary()["scale"]["source"] == "bonemap scale.ratio"


def test_planted_feet_out_of_reach_lower_the_hips():
    """Both feet planted while the root rises 6 cm: straight legs can't reach, so the hips come down."""
    _, sk, rt = make()
    pos, rot = F.default_soma_rest()
    T = 20
    root = np.tile(pos[0], (T, 1)).astype(np.float64)
    root[:, 1] += np.linspace(0, 0.06, T)
    m = F.soma_motion(np.tile(rot, (T, 1, 1)), root.astype(np.float32), 30.0, foot_contacts=np.ones((T, 4), np.float32))
    rep: dict = {}
    hips_t, L = rt.solve_clip(m, foot_ik=True, report=rep)
    _, _, wp = world(sk, rt, hips_t, L)
    for foot in ("l_foot", "r_foot"):
        assert np.abs(wp[:, sk.index[foot]] - wp[0, sk.index[foot]]).max() < 2e-3, foot
    assert rep["foot_ik"]["hips_lowered_frames"] > 10 and rep["foot_ik"]["max_hips_drop_m"] > 0.05
    assert rep["foot_ik"]["unreachable_frames"] == 0


def test_bonemaps_that_cant_drive_the_rig_are_refused():
    from chs_server.retarget import core

    bm = bonemap_doc()
    bm.update(is_humanoid=False, notes=["it stands on 4 legs"])
    with pytest.raises(solve.RetargetError, match="isn't a humanoid.*4 legs"):
        core.load_rig(character_glb(), bm)
    # duplicate bone names: refused, not renamed
    dup = _edit_glb(character_glb(), lambda g: g["nodes"][3].update(name="spine01"))
    with pytest.raises(solve.RetargetError, match="unique.*spine01"):
        core.load_rig(dup, bonemap_doc())
    # two skins: the one holding the mapped bones is used, and the report says so
    two = _edit_glb(character_glb(), lambda g: g["skins"].append({"name": "Props", "joints": [0, 1]}))
    rig = core.load_rig(two, bonemap_doc())
    rt = solve.Retargeter(rig.skeleton, rig.bonemap, *F.default_soma_rest())
    assert any("2 skins" in w for w in rt.summary()["warnings"])


def test_job_errors_have_their_own_codes(_restore_env):
    with make_client(CHS_RETARGET_MAX_FRAMES="10") as tc:
        wait_running(tc)
        good = {"glb": data_url(character_glb(), "model/gltf-binary"),
                "bonemap": data_url(json.dumps(bonemap_doc()).encode(), "application/json"),
                "motion": data_url(F.motion_bytes(walk_motion(T=30)), "application/octet-stream")}
        r = tc.post("/v1/retarget/jobs", json={**good, "clipname": "typo"})
        assert r.status_code == 400 and "clipname" in r.json()["error"]["message"]
        bad = dict(bonemap_doc(), is_humanoid=False)
        r = tc.post("/v1/retarget/jobs", json={**good, "bonemap": data_url(json.dumps(bad).encode(), "application/json")})
        assert r.status_code == 400 and "isn't a humanoid" in r.json()["error"]["message"]
        job = wait_job(tc, tc.post("/v1/retarget/jobs", json=good).json()["id"])  # 30 frames, the limit is 10
        assert job["status"] == "failed" and job["error"]["code"] == "retarget_failed"
        assert "CHS_RETARGET_MAX_FRAMES" in job["error"]["message"]


def test_live_session_takes_its_rest_from_a_motion(_restore_env):
    with make_client() as tc:
        wait_running(tc)
        pos, rot = F.default_soma_rest()
        rest = F.soma_motion(rot[None], pos[:1] * 1.25, 30.0, rest_local_pos=pos * 1.25)
        with tc.websocket_connect("/v1/retarget/ws") as ws:
            ws.send_json({"op": "open", "glb": data_url(character_glb(), "model/gltf-binary"), "foot_ik": False,
                          "bonemap": data_url(json.dumps(bonemap_doc()).encode(), "application/json"),
                          "rest": data_url(F.motion_bytes(rest), "application/octet-stream")})
            opened = ws.receive_json()
            assert opened["event"] == "opened", opened
            assert opened["rest"]["source"] == "data: URL" and opened["rest"]["scale_ratio"] == pytest.approx(0.8, rel=1e-4)
            root = pos[0] * 1.25 + np.array([0, 0, 1.0])
            ws.send_bytes(np.concatenate([root, rot.reshape(-1), np.zeros(4)]).astype("<f4").tobytes())
            out = np.frombuffer(ws.receive_bytes(), dtype="<f4")
        g, sk, _ = make()
        rt = solve.Retargeter(sk, bonemap_doc(), rest.rest_local_pos, rest.rest_local_rot)
        hips_t, _ = rt.solve(rot, root)
        assert np.allclose(out[:3], hips_t, atol=1e-3)
        _, _, wp = world(sk, rt, hips_t[None], np.broadcast_to(sk.rest_r, (1, len(sk), 4)))
        assert np.allclose(wp[0, rt.hips] - soma_world()["Hips"], [0, 0, 0.8], atol=1e-4)  # 1 m of SOMA = 0.8 m here


def test_a_bonemap_from_the_bonemap_service(_restore_env):
    """The real labeller's map (a 5-bone spine spread as lists, one neck bone on Neck2 with Neck1 unmapped) by
    core:// URI, then the retarget job: the same pose as with the hand-written map."""
    pytest.importorskip("chs_server.bonemap.service")
    with make_client(CHS_BONEMAP_ENABLED="true") as tc:
        wait_running(tc)
        glb = character_glb(character_layout(a_pose_deg=30), seed=8)
        r = tc.post("/v1/bonemap/jobs/form", files={"glb": ("hero.glb", glb, "model/gltf-binary")})
        assert r.status_code == 202, r.text
        deadline = time.time() + 30
        while (job := tc.get(f"/v1/bonemap/jobs/{r.json()['id']}").json())["status"] not in ("done", "failed") and time.time() < deadline:
            time.sleep(0.05)
        assert job["status"] == "done", job
        bm = tc.get(job["urls"]["bonemap.json"]).json()
        assert bm["map"]["Spine1"] == ["spine01", "spine02"] and bm["map"]["Neck1"] == ["neck"] and bm["map"]["Neck2"] == ["neck"]  # one neck bone plays both
        m = walk_motion(T=20)
        r = tc.post("/v1/retarget/jobs/form", files={"glb": ("hero.glb", glb, "model/gltf-binary"),
                                                    "motion": ("m.npz", F.motion_bytes(m), "application/octet-stream")},
                    data={"params": json.dumps({"bonemap": job["uris"]["bonemap.json"], "clip_name": "Walk"})})
        assert r.status_code == 202, r.text
        rj = wait_job(tc, r.json()["id"])
        assert rj["status"] == "done", rj
        rep = tc.get(rj["urls"]["report.json"]).json()
        assert rep["rest_correction_deg"]["l_upperarm"] == pytest.approx(30, abs=0.5)
        _, sk, rt = make(glb, bonemap_doc())
        hips_t, L = rt.solve_clip(m)
        _, _, wp = world(sk, rt, hips_t, L)
        shown = three_eval(tc.get(rj["urls"]["animated.glb"]).content, "Walk", 19 / 30)
        for n in ("l_hand", "r_foot", "head", "hips"):
            assert np.allclose(shown[n], wp[19, sk.index[n]], atol=2e-3), n
