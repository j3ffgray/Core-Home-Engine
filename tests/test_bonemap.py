"""Bone labelling: SOMA's 30 joints mapped onto a rigged GLB's bones.

* the labeller on its own: name tables (Mixamo, Unreal, VRM, Rigify, SOMA), Puppeteer-style generic
  names read from the tree (T pose, arms hanging down, short and long spines), things that aren't
  humanoids, overrides;
* GLB reading: world transforms under a scaled, rotated armature, the rig service's own GLB;
* the service through the REST API (mock mode): upload, a core:// rig job as input, overrides.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time

import numpy as np
import pytest

from tests.rig_sample import _Builder, box, creature_glb, creature_skeleton

LOCAL = ("127.0.0.1", 50000)


@pytest.fixture(autouse=True)
def _restore_env():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


# ---------------------------------------------------------------------------- synthetic skeletons


def _rot_about(p, pivot, angle_deg, axis="z"):
    """Rotate point p about pivot (degrees, right hand rule)."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    x, y, z = (np.asarray(p, float) - pivot)
    if axis == "z":
        x, y = c * x - s * y, s * x + c * y
    return (np.array([x, y, z]) + pivot).tolist()


def human(convention: str = "mixamo", *, arm_angle: float = 0.0, spine: int = 3, neck: int = 1, fingers: bool = True,
          clavicle: bool = True, toes: bool = True, head_end: bool = True, prefix: str = ""):
    """A 1.8 m human facing +Z (its left at +X) as (names, parents, positions). ``arm_angle``: degrees the
    arms hang below horizontal (0 = T pose, 45 = A pose, 85 = down at the sides)."""
    bones: list[tuple[str, str | None, list[float]]] = []

    def add(key, parent, pos):
        bones.append((key, parent, [float(v) for v in pos]))
        return key

    add("hips", None, (0, 1.0, 0))
    prev = "hips"
    ys = np.linspace(1.0, 1.4, spine + 1)[1:]
    for k, y in enumerate(ys):
        prev = add(f"spine{k}", prev, (0, y, 0))
    chest = prev
    ny = np.linspace(1.4, 1.58, neck + 1)[1:] if neck else []
    for k, y in enumerate(ny):
        prev = add(f"neck{k}", prev, (0, y, 0))
    head = add("head", prev, (0, 1.6 if neck else 1.5, 0))
    if head_end:
        add("headend", head, (0, 1.8, 0))
    add("jaw", head, (0, 1.58, 0.06))
    add("eye.L", head, (0.03, 1.68, 0.08))
    add("eye.R", head, (-0.03, 1.68, 0.08))
    for s, x in (("L", 1), ("R", -1)):
        sh = np.array([0.18 * x, 1.45, 0.0])
        root = chest
        if clavicle:
            root = add(f"clav.{s}", chest, (0.04 * x, 1.45, 0))
        dn = -arm_angle * x  # rotate the arm down about z
        pts = {"upper": sh, "fore": [0.46 * x, 1.45, 0], "hand": [0.72 * x, 1.45, 0]}
        pts = {k: _rot_about(v, sh, dn) for k, v in pts.items()}
        u = add(f"upper.{s}", root, pts["upper"])
        f = add(f"fore.{s}", u, pts["fore"])
        h = add(f"hand.{s}", f, pts["hand"])
        if fingers:
            for fname, z, length in (("thumb", 0.05, 0.12), ("index", 0.025, 0.17), ("middle", 0.0, 0.18),
                                     ("ring", -0.025, 0.17), ("pinky", -0.05, 0.14)):
                p = h
                base = np.array([0.78 * x if fname != "thumb" else 0.75 * x, 1.45, z])
                for k in range(4):
                    q = base + np.array([x * length * k / 3, 0, 0.02 * (fname == "thumb") * k])
                    p = add(f"{fname}{k + 1}.{s}", p, _rot_about(q, sh, dn))
        t = add(f"thigh.{s}", "hips", (0.09 * x, 0.95, 0))
        sn = add(f"shin.{s}", t, (0.09 * x, 0.52, 0.01))
        ft = add(f"foot.{s}", sn, (0.09 * x, 0.08, 0))
        if toes:
            tb = add(f"toe.{s}", ft, (0.09 * x, 0.02, 0.12))
            add(f"toeend.{s}", tb, (0.09 * x, 0.02, 0.2))
    keys = [k for k, _, _ in bones]
    if convention == "generic":  # Puppeteer-like: joint0, joint1, ... in tree order
        names = {k: f"joint{i}" for i, k in enumerate(keys)}
    else:
        names = {k: NAMING[convention](k, spine, neck) for k in keys}
    parents = [keys.index(p) if p else -1 for _, p, _ in bones]
    return [prefix + names[k] for k in keys], parents, np.array([p for _, _, p in bones])


def _mixamo(k, spine, neck):
    side = {"L": "Left", "R": "Right"}
    fixed = {"hips": "Hips", "head": "Head", "headend": "HeadTop_End", "jaw": "Jaw"}
    if k in fixed:
        return fixed[k]
    if k.startswith("spine"):
        i = int(k[5:])
        return "Spine" if i == 0 else f"Spine{i}"
    if k.startswith("neck"):
        return "Neck" if k == "neck0" else f"Neck{k[4:]}"
    part, s = k.split(".")
    S = side[s]
    table = {"eye": "Eye", "clav": "Shoulder", "upper": "Arm", "fore": "ForeArm", "hand": "Hand", "thigh": "UpLeg",
             "shin": "Leg", "foot": "Foot", "toe": "ToeBase", "toeend": "Toe_End"}
    if part in table:
        return S + table[part]
    return f"{S}Hand{part[:-1].capitalize()}{part[-1]}"


def _unreal(k, spine, neck):
    fixed = {"hips": "pelvis", "head": "head", "headend": "head_end", "jaw": "jaw"}
    if k in fixed:
        return fixed[k]
    if k.startswith("spine"):
        return f"spine_{int(k[5:]) + 1:02d}"
    if k.startswith("neck"):
        return f"neck_{int(k[4:]) + 1:02d}"
    part, s = k.split(".")
    s = s.lower()
    table = {"eye": "eye", "clav": "clavicle", "upper": "upperarm", "fore": "lowerarm", "hand": "hand", "thigh": "thigh",
             "shin": "calf", "foot": "foot", "toe": "ball", "toeend": "ball_end"}
    if part in table:
        return f"{table[part]}_{s}"
    return f"{part[:-1]}_{int(part[-1]):02d}_{s}"


def _vrm(k, spine, neck):
    fixed = {"hips": "hips", "head": "head", "headend": "headEnd", "jaw": "jaw"}
    if k in fixed:
        return fixed[k]
    if k.startswith("spine"):
        return ["spine", "chest", "upperChest", "spine3", "spine4"][int(k[5:])]
    if k.startswith("neck"):
        return "neck" if k == "neck0" else f"neck{k[4:]}"
    part, s = k.split(".")
    S = "left" if s == "L" else "right"
    table = {"eye": "Eye", "clav": "Shoulder", "upper": "UpperArm", "fore": "LowerArm", "hand": "Hand", "thigh": "UpperLeg",
             "shin": "LowerLeg", "foot": "Foot", "toe": "Toes", "toeend": "ToesEnd"}
    if part in table:
        return S + table[part]
    return S + part[:-1].capitalize() + ["Proximal", "Intermediate", "Distal", "End"][int(part[-1]) - 1]


def _rigify(k, spine, neck):
    fixed = {"hips": "spine", "head": "head", "headend": "head_end", "jaw": "jaw"}
    if k in fixed:
        return fixed[k]
    if k.startswith("spine"):
        return f"spine.{int(k[5:]) + 1:03d}"
    if k.startswith("neck"):
        return f"neck.{int(k[4:]) + 1:03d}"
    part, s = k.split(".")
    table = {"eye": "eye", "clav": "shoulder", "upper": "upper_arm", "fore": "forearm", "hand": "hand", "thigh": "thigh",
             "shin": "shin", "foot": "foot", "toe": "toe", "toeend": "toe_end"}
    if part in table:
        return f"{table[part]}.{s}"
    return f"{'f_' if part[:-1] not in ('thumb',) else ''}{part[:-1]}.{int(part[-1]):02d}.{s}"


def _soma(k, spine, neck):
    fixed = {"hips": "Hips", "head": "Head", "headend": "HeadEnd", "jaw": "Jaw"}
    if k in fixed:
        return fixed[k]
    if k.startswith("spine"):
        return ["Spine1", "Spine2", "Chest", "Chest2", "Chest3"][int(k[5:])]
    if k.startswith("neck"):
        return f"Neck{int(k[4:]) + 1}"
    part, s = k.split(".")
    S = "Left" if s == "L" else "Right"
    table = {"eye": "Eye", "clav": "Shoulder", "upper": "Arm", "fore": "ForeArm", "hand": "Hand", "thigh": "Leg",
             "shin": "Shin", "foot": "Foot", "toe": "ToeBase", "toeend": "ToeEnd"}
    if part in table:
        return S + table[part]
    if part[-1] == "4":
        return f"{S}Hand{part[:-1].capitalize()}End"
    return f"{S}Hand{part[:-1].capitalize()}{part[-1]}"


NAMING = {"mixamo": _mixamo, "unreal": _unreal, "vrm": _vrm, "rigify": _rigify, "soma": _soma, "keys": lambda k, s, n: k}


def label(names, parents, P, **kw):
    from chs_server.bonemap.label import analyze_skeleton

    return analyze_skeleton(names, parents, P, **kw)


# ---------------------------------------------------------------------------- name tables


EXPECT_MIXAMO = {
    "Hips": ["Hips"], "Spine1": ["Spine"], "Spine2": ["Spine1"], "Chest": ["Spine2"], "Neck1": ["Neck"], "Neck2": ["Neck"],
    "Head": ["Head"], "Jaw": ["Jaw"], "LeftEye": ["LeftEye"], "RightEye": ["RightEye"],
    "LeftShoulder": ["LeftShoulder"], "LeftArm": ["LeftArm"], "LeftForeArm": ["LeftForeArm"], "LeftHand": ["LeftHand"],
    "LeftHandThumbEnd": ["LeftHandThumb4"], "LeftHandMiddleEnd": ["LeftHandMiddle4"],
    "LeftLeg": ["LeftUpLeg"], "LeftShin": ["LeftLeg"], "LeftFoot": ["LeftFoot"], "LeftToeBase": ["LeftToeBase"],
}


@pytest.mark.parametrize("prefix", ["mixamorig:", "", "mixamorig1:"])
def test_mixamo_names(prefix):
    names, parents, P = human("mixamo", prefix=prefix)
    lab = label(names, parents, P)
    assert lab.method == "names:mixamo" and lab.is_humanoid
    for joint, bones in EXPECT_MIXAMO.items():
        assert lab.map[joint] == [prefix + b for b in bones], joint
        if joint.startswith("Left"):
            right = "Right" + joint[4:]
            assert lab.map[right] == [prefix + b.replace("Left", "Right") for b in bones], right
    assert lab.rest["pose"] == "T" and abs(lab.rest["arm_angle_deg"]) < 1
    assert lab.confidence >= 0.9
    assert prefix + "HeadTop_End" in lab.unused_bones and prefix + "LeftHandIndex1" in lab.unused_bones
    assert lab.unmapped == []
    assert any("Neck1 and Neck2 share" in n for n in lab.notes)
    assert 0.7 < lab.scale["ratio"] < 1.3


def test_unreal_mannequin_names_with_five_spine_bones():
    names, parents, P = human("unreal", spine=5, neck=2, arm_angle=45)
    # UE extras: a root at the floor above the pelvis, twist bones and IK bones beside the chain
    names = ["root", *names]
    parents = [-1, *[p + 1 for p in parents]]
    P = np.vstack([[0, 0, 0], P])
    parents[names.index("pelvis")] = 0
    for s, x in (("l", 1), ("r", -1)):
        up = names.index(f"upperarm_{s}")
        names.append(f"upperarm_twist_01_{s}")
        parents.append(up)
        P = np.vstack([P, (P[up] + P[names.index(f"lowerarm_{s}")]) / 2])
        names.append(f"ik_foot_{s}")
        parents.append(0)
        P = np.vstack([P, P[names.index(f"foot_{s}")]])
    lab = label(names, parents, P)
    assert lab.method == "names:unreal" and lab.is_humanoid
    assert lab.map["Hips"] == ["pelvis"]
    assert lab.map["Spine1"] == ["spine_01", "spine_02"] and lab.map["Spine2"] == ["spine_03"]
    assert lab.map["Chest"] == ["spine_04", "spine_05"]
    assert lab.map["Neck1"] == ["neck_01"] and lab.map["Neck2"] == ["neck_02"]
    assert lab.map["LeftLeg"] == ["thigh_l"] and lab.map["LeftShin"] == ["calf_l"] and lab.map["RightToeBase"] == ["ball_r"]
    assert lab.map["LeftShoulder"] == ["clavicle_l"] and lab.map["LeftForeArm"] == ["lowerarm_l"]
    assert {"root", "upperarm_twist_01_l", "ik_foot_r"} <= set(lab.unused_bones)
    assert lab.rest["pose"] == "A" and 40 < lab.rest["arm_angle_deg"] < 50


def test_vrm_names_and_the_vrm_extension():
    names, parents, P = human("vrm")
    lab = label(names, parents, P)
    assert lab.method == "names:vrm"
    assert lab.map["Spine1"] == ["spine"] and lab.map["Chest"] == ["upperChest"]
    assert lab.map["LeftLeg"] == ["leftUpperLeg"] and lab.map["LeftShin"] == ["leftLowerLeg"]
    assert lab.map["LeftHandThumbEnd"] == ["leftThumbEnd"]
    # VRoid-style node names with the humanoid list from the VRM extension
    odd = [f"Bone{i:03d}" for i in range(len(names))]
    humanoid = {n: odd[i] for i, n in enumerate(names) if n[0].islower() and not n.endswith("End")}
    lab2 = label(odd, parents, P, humanoid=humanoid)
    assert lab2.method == "names:vrm"
    assert lab2.map["LeftArm"] == [odd[names.index("leftUpperArm")]]
    assert lab2.map["RightFoot"] == [odd[names.index("rightFoot")]]


def test_rigify_names_with_deform_prefix_and_segments():
    names, parents, P = human("rigify", spine=4)
    names = ["DEF-" + n for n in names]
    lab = label(names, parents, P)
    assert lab.method.startswith("names:") and lab.is_humanoid
    assert lab.map["Hips"] == ["DEF-spine"]  # Rigify's first spine bone is the hips
    assert lab.map["LeftLeg"] == ["DEF-thigh.L"] and lab.map["RightShin"] == ["DEF-shin.R"]
    assert lab.map["LeftHandMiddleEnd"] == ["DEF-f_middle.04.L"]
    assert lab.map["Spine2"] == ["DEF-spine.002", "DEF-spine.003"]


def test_soma_names_map_to_themselves():
    names, parents, P = human("soma")
    lab = label(names, parents, P)
    assert lab.method == "names:soma"
    for j in ("Hips", "Spine1", "Spine2", "Chest", "Head", "LeftArm", "LeftForeArm", "LeftHand", "LeftLeg", "LeftShin",
              "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "LeftHandThumbEnd", "LeftHandMiddleEnd"):
        assert lab.map[j] == [j], j


def test_names_that_break_the_hierarchy_fall_back_to_the_tree():
    names, parents, P = human("mixamo")
    i, j = names.index("LeftForeArm"), names.index("LeftHand")
    names[i], names[j] = names[j], names[i]  # hand above the forearm
    lab = label(names, parents, P)
    assert lab.method.startswith("topology") and lab.is_humanoid
    assert "hierarchy" in lab.checks["names"]
    assert lab.map["LeftForeArm"] == ["LeftHand"]  # by position, whatever the name says


def test_model_facing_minus_z_by_names():
    names, parents, P = human("mixamo")
    P = P * np.array([-1, 1, -1])  # turned 180 degrees about Y
    lab = label(names, parents, P)
    assert lab.forward == "-Z" and lab.map["LeftArm"] == ["LeftArm"]
    assert any("faces -Z" in n for n in lab.notes)


# ---------------------------------------------------------------------------- generic names: the tree


def generic_map(lab, names_generic, names_mixamo):
    """The labelling of a generic-named skeleton, written with the Mixamo names of the same bones."""
    to = dict(zip(names_generic, names_mixamo))
    return {j: [to[b] for b in v] for j, v in lab.map.items()}


@pytest.mark.parametrize("arm_angle", [0, 45, 85])
def test_generic_names_by_topology(arm_angle):
    g, parents, P = human("generic", arm_angle=arm_angle)
    mx, _, _ = human("mixamo", arm_angle=arm_angle)
    lab = label(g, parents, P)
    assert lab.method.startswith("topology") and lab.is_humanoid, lab.reason
    m = generic_map(lab, g, mx)
    for joint in ("Hips", "Spine1", "Spine2", "Chest", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
                  "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightArm", "RightHand", "RightLeg", "RightFoot",
                  "LeftHandThumbEnd", "LeftHandMiddleEnd", "RightHandThumbEnd"):
        assert m[joint] == EXPECT_MIXAMO.get(joint, [b.replace("Left", "Right") for b in EXPECT_MIXAMO.get(
            joint.replace("Right", "Left"), [])]) or m[joint] == [b.replace("Left", "Right") for b in EXPECT_MIXAMO[
            joint.replace("Right", "Left")]], joint
    pose = {0: "T", 45: "A", 85: "A"}[arm_angle]
    assert lab.rest["pose"] == pose
    assert lab.confidence >= (0.7 if arm_angle < 80 else 0.6)


def test_puppeteer_creature_with_rig_labels():
    """The rig tests' creature, labelled as the rig service labels it (rig.json)."""
    from chs_server.rig import glb, rigdata

    sk = creature_skeleton()
    prep = glb.prepare(creature_glb())
    doc = rigdata.rig_document(sk, prep.V.min(0), prep.V.max(0), source_file="c.glb", approach={}, skin_source="geometric",
                               files={}, mesh={})
    bones = glb.bone_names(sk["names"])
    lab = label(bones, sk["parents"], sk["joints"], rig_doc=doc, bounds=(prep.V.min(0), prep.V.max(0)))
    assert lab.is_humanoid and lab.method == "topology+rig.json", lab.reason
    b = dict(zip(sk["names"], bones))
    assert lab.map["Hips"] == [b["hip"]] and lab.map["Head"] == [b["head"]]
    assert lab.map["LeftArm"] == [b["l_shoulder"]] and lab.map["LeftForeArm"] == [b["l_elbow"]] and lab.map["LeftHand"] == [b["l_hand"]]
    assert lab.map["RightArm"] == [b["r_shoulder"]]
    assert lab.map["LeftLeg"] == [b["l_thigh"]] and lab.map["LeftShin"] == [b["l_knee"]] and lab.map["LeftFoot"] == [b["l_foot"]]
    assert lab.map["RightLeg"] == [b["r_thigh"]]
    # arms hang from the neck joint, which is the top of the spine here
    assert lab.map["Chest"] == [b["neck"]] and lab.map["Spine1"] == lab.map["Spine2"] == [b["spine"]]
    assert lab.map["Neck1"] == lab.map["Neck2"] == [b["head"]]  # no neck bone between: folded into the head
    assert b["head_top"] in lab.unused_bones


def puppeteer_arms_down():
    """A Puppeteer-style skeleton (generic names, no clavicles, no fingers) with the arms hanging at the sides."""
    names = ["joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "joint8", "joint9", "joint10",
             "joint11", "joint12", "joint13", "joint14", "joint15", "joint16", "joint17", "joint18"]
    J = [(0, 0.95, 0), (0, 1.15, 0), (0, 1.38, 0), (0, 1.52, 0), (0, 1.62, 0), (0, 1.82, 0),
         (0.19, 1.42, 0), (0.21, 1.14, 0.0), (0.22, 0.88, 0.02), (0.22, 0.72, 0.03),
         (-0.19, 1.42, 0), (-0.21, 1.14, 0.0), (-0.22, 0.88, 0.02), (-0.22, 0.72, 0.03),
         (0.1, 0.9, 0), (0.1, 0.5, 0.02), (0.1, 0.07, 0),
         (-0.1, 0.9, 0), (-0.1, 0.5, 0.02)]
    parents = [-1, 0, 1, 2, 3, 4, 2, 6, 7, 8, 2, 10, 11, 12, 0, 14, 15, 0, 17]
    names.append("joint19")
    J.append((-0.1, 0.07, 0))
    parents.append(18)
    return names, parents, np.array(J, float)


def test_arms_down_are_arms_even_when_labelled_legs():
    from chs_server.rig.rigdata import analyze_rig

    names, parents, P = puppeteer_arms_down()
    R = analyze_rig({"joints": P.tolist(), "parents": parents, "root": 0}, P.min(0), P.max(0))
    assert "leg" in {R["cls"][i] for i in (7, 8, 9)}  # direction alone gets the hanging arm wrong
    lab = label(names, parents, P)
    assert lab.is_humanoid, lab.reason
    assert lab.map["LeftArm"] == ["joint6"] and lab.map["LeftForeArm"] == ["joint7"] and lab.map["LeftHand"] == ["joint8"]
    assert lab.map["LeftHandMiddleEnd"] == ["joint9"]
    assert lab.map["RightArm"] == ["joint10"] and lab.map["RightHand"] == ["joint12"]
    assert lab.map["LeftLeg"] == ["joint14"] and lab.map["LeftShin"] == ["joint15"] and lab.map["LeftFoot"] == ["joint16"]
    assert lab.map["RightFoot"] == ["joint19"]
    assert lab.map["Neck1"] == lab.map["Neck2"] == ["joint3"] and lab.map["Head"] == ["joint4"] and "joint5" in lab.unused_bones
    assert lab.checks["relabelled"] and any("relabelled" in n for n in lab.notes)
    assert lab.rest["pose"] == "other" and lab.rest["arm_angle_deg"] > 80


@pytest.mark.parametrize("n, expect", [
    (1, (["s0"], ["s0"], ["s0"])),
    (2, (["s0"], ["s0"], ["s1"])),
    (3, (["s0"], ["s1"], ["s2"])),
    (4, (["s0"], ["s1", "s2"], ["s3"])),
    (5, (["s0", "s1"], ["s2"], ["s3", "s4"])),
])
def test_spine_spread_over_spine1_spine2_chest(n, expect):
    g, parents, P = human("generic", spine=n)
    keys = _keys(spine=n)
    lab = label(g, parents, P)
    assert lab.is_humanoid, lab.reason
    back = dict(zip(g, keys))
    got = tuple([back[b].replace("spine", "s") for b in lab.map.get(j, [])] for j in ("Spine1", "Spine2", "Chest"))
    assert got == expect
    if n != 3:
        assert any("spine has" in note for note in lab.notes)


def _keys(**kw):
    return human("keys", **kw)[0]


def test_two_neck_bones_and_none():
    g, parents, P = human("generic", neck=2)
    keys = _keys(neck=2)
    back = dict(zip(g, keys))
    lab = label(g, parents, P)
    assert [back[b] for b in lab.map["Neck1"]] == ["neck0"] and [back[b] for b in lab.map["Neck2"]] == ["neck1"]
    g, parents, P = human("generic", neck=1)
    back = dict(zip(g, _keys(neck=1)))
    lab = label(g, parents, P)
    assert [back[b] for b in lab.map["Neck1"]] == [back[b] for b in lab.map["Neck2"]] == ["neck0"]
    g, parents, P = human("generic", neck=0)
    keys = _keys(neck=0)
    back = dict(zip(g, keys))
    lab = label(g, parents, P)
    assert [back[b] for b in lab.map["Head"]] == ["head"] and lab.map["Neck1"] == lab.map["Neck2"] == lab.map["Head"]


# ---------------------------------------------------------------------------- not humanoids


def quadruped():
    """A dog: spine along Z, four legs to the floor, a neck and head forward, a tail."""
    names, J, parents = [], [], []

    def add(n, p, pos):
        names.append(n), J.append(pos), parents.append(names.index(p) if p else -1)

    add("pelvis", None, (0, 0.6, -0.4))
    add("spine1", "pelvis", (0, 0.62, -0.1))
    add("chest", "spine1", (0, 0.62, 0.25))
    add("neck", "chest", (0, 0.8, 0.4))
    add("head", "neck", (0, 0.95, 0.5))
    add("nose", "head", (0, 0.92, 0.7))
    add("tail1", "pelvis", (0, 0.62, -0.6))
    add("tail2", "tail1", (0, 0.66, -0.8))
    for s, x in (("l", 1), ("r", -1)):
        for end, z, attach in (("front", 0.25, "chest"), ("back", -0.4, "pelvis")):
            add(f"{end}_up_{s}", attach, (0.12 * x, 0.55, z))
            add(f"{end}_mid_{s}", f"{end}_up_{s}", (0.12 * x, 0.3, z + 0.03))
            add(f"{end}_paw_{s}", f"{end}_mid_{s}", (0.12 * x, 0.03, z + 0.05))
    return names, parents, np.array(J, float)


def chair():
    names = ["seat", "leg_fl", "leg_fr", "leg_bl", "leg_br", "back1", "back2", "arm_l", "arm_l2", "arm_r", "arm_r2"]
    J = [(0, 0.45, 0), (0.22, 0.0, 0.22), (-0.22, 0.0, 0.22), (0.22, 0.0, -0.22), (-0.22, 0.0, -0.22), (0, 0.7, -0.25),
         (0, 1.0, -0.25), (0.25, 0.65, -0.2), (0.25, 0.65, 0.2), (-0.25, 0.65, -0.2), (-0.25, 0.65, 0.2)]
    parents = [-1, 0, 0, 0, 0, 0, 5, 0, 7, 0, 9]
    return names, parents, np.array(J, float)


@pytest.mark.parametrize("make, why", [(quadruped, "legs"), (chair, "legs")])
def test_not_humanoid(make, why):
    names, parents, P = make()
    lab = label(names, parents, P)
    assert lab.is_humanoid is False and lab.confidence == 0
    assert why in lab.reason and lab.notes[0].startswith("not a humanoid")


def test_lying_down_is_not_humanoid():
    g, parents, P = human("generic")
    P = P[:, [1, 0, 2]] * np.array([1, 1, 1])  # rotated onto its side: spine along X
    lab = label(g, parents, P)
    assert lab.is_humanoid is False


# ---------------------------------------------------------------------------- overrides


def test_partial_override_wins_and_complete_override_is_taken_as_is():
    names, parents, P = human("mixamo")
    lab = label(names, parents, P, bone_map_override={"LeftHandMiddleEnd": ["LeftHandIndex4"], "Jaw": []})
    assert lab.map["LeftHandMiddleEnd"] == ["LeftHandIndex4"] and "Jaw" not in lab.map and "Jaw" in lab.unmapped
    assert lab.method == "names:mixamo+override"
    full = {j: v for j, v in lab.map.items()}
    from chs_server.motion.formats import SOMA30_JOINTS

    full.update({j: [] for j in SOMA30_JOINTS if j not in full})
    full["Head"] = ["HeadTop_End"]
    lab2 = label(names, parents, P, bone_map_override={"map": full})
    assert lab2.method == "override" and lab2.map["Head"] == ["HeadTop_End"] and lab2.confidence == 1.0
    # an override can make a skeleton the labeller gave up on usable
    qn, qp, qP = quadruped()
    m = {"Hips": ["pelvis"], "Head": ["head"], "LeftArm": ["front_up_l"], "LeftHand": ["front_paw_l"],
         "RightArm": ["front_up_r"], "RightHand": ["front_paw_r"], "LeftLeg": ["back_up_l"], "LeftFoot": ["back_paw_l"],
         "RightLeg": ["back_up_r"], "RightFoot": ["back_paw_r"]}
    lab3 = label(qn, qp, qP, bone_map_override=m)
    assert lab3.is_humanoid and lab3.map["LeftArm"] == ["front_up_l"]


def test_bad_override_is_explained():
    from chs_server.motion.formats import FormatError

    names, parents, P = human("mixamo")
    with pytest.raises(FormatError, match="isn't one of SOMA"):
        label(names, parents, P, bone_map_override={"LeftElbow": ["LeftForeArm"]})
    with pytest.raises(FormatError, match="isn't a bone"):
        label(names, parents, P, bone_map_override={"LeftArm": ["Nope"]})


def test_label_skeleton_returns_a_valid_bonemap():
    from chs_server.bonemap.label import label_skeleton
    from chs_server.motion.formats import BoneMap, load_bonemap, skeleton_hash

    names, parents, P = human("mixamo", prefix="mixamorig:", spine=5)
    bm = label_skeleton(names, parents, P)
    assert isinstance(bm, BoneMap) and bm.is_humanoid and bm.skeleton_hash == skeleton_hash(names, parents)
    again = load_bonemap(bm.to_dict())
    assert again.map == bm.map and again.map["Neck1"] == again.map["Neck2"] == ["mixamorig:Neck"]  # shared
    # not a humanoid: still a valid (empty-ish) map that says so
    qn, qp, qP = quadruped()
    nb = label_skeleton(qn, qp, qP)
    assert nb.is_humanoid is False and nb.confidence == 0 and load_bonemap(nb.to_dict())


# ---------------------------------------------------------------------------- GLB files


def skinned_glb(names, parents, P, *, armature_scale=1.0, armature_rot=None, extras=None, vrm=None) -> bytes:
    """A GLB with one skinned box and these bones (identity rotations) under an ``Armature`` node."""
    from chs_server.rig.glb import local_matrix

    b = _Builder()
    g = b.gltf
    arm = {"name": "Armature", "scale": [armature_scale] * 3}
    if armature_rot is not None:
        arm["rotation"] = armature_rot
    A = local_matrix(arm)
    Ainv = np.linalg.inv(A[:3, :3])
    P = np.asarray(P, float)
    nodes = [arm]
    for i, n in enumerate(names):
        p = parents[i]
        rel = P[i] - (P[p] if p >= 0 else A[:3, 3])
        nodes.append({"name": n, "translation": (Ainv @ rel).tolist()})
    for i, p in enumerate(parents):
        nodes[(p + 1) if p >= 0 else 0].setdefault("children", []).append(i + 1)
    V, N, _, I = box(center=(0, 0.9, 0), size=(0.6, 1.8, 0.3))
    prim = {"attributes": {"POSITION": b.acc(V, "VEC3", minmax=True), "NORMAL": b.acc(N, "VEC3"),
                           "JOINTS_0": b.acc(np.zeros((len(V), 4), np.uint8), "VEC4"),
                           "WEIGHTS_0": b.acc(np.tile(np.array([[1, 0, 0, 0]], np.float32), (len(V), 1)), "VEC4")},
            "indices": b.acc(I, "SCALAR", target=34963)}
    g["meshes"] = [{"name": "Body", "primitives": [prim]}]
    nodes.append({"name": "Body", "mesh": 0, "skin": 0})
    ibm = np.tile(np.eye(4, dtype=np.float32), (len(names), 1, 1))
    g["skins"] = [{"joints": list(range(1, len(names) + 1)), "inverseBindMatrices": b.acc(ibm.reshape(len(names), 16), "MAT4", target=None)}]
    g["nodes"] = nodes
    if extras:
        nodes[0]["extras"] = extras
    if vrm:
        g["extensions"] = {"VRMC_vrm": {"humanoid": {"humanBones": {k: {"node": names.index(v) + 1} for k, v in vrm.items()}}}}
        g["extensionsUsed"] = ["VRMC_vrm"]
    g["scenes"] = [{"nodes": [0, len(nodes) - 1]}]
    g["scene"] = 0
    return b.glb()


def test_glb_skeleton_under_a_scaled_rotated_armature():
    """Mixamo through Blender: centimetres, Z up inside an Armature turned 90 degrees and scaled 0.01."""
    from chs_server.bonemap import glbskel

    names, parents, P = human("mixamo", prefix="mixamorig:")
    rot = [math.sin(math.pi / 4), 0, 0, math.cos(math.pi / 4)]
    data = skinned_glb(names, parents, P, armature_scale=0.01, armature_rot=rot)
    sk = glbskel.read_skeleton(data)
    assert sk.names == names and sk.parents == parents
    assert np.abs(sk.positions - P).max() < 1e-6
    assert sk.bounds is not None and sk.rig_doc is None


def test_glb_without_a_skin_is_explained():
    from chs_server.bonemap import glbskel

    with pytest.raises(glbskel.NoSkeleton, match="no skin"):
        glbskel.read_skeleton(creature_glb())


def rigged_creature() -> bytes:
    """The rig service's own output for the creature: a skinned GLB with rig.json in the Rig node's extras."""
    from chs_server.rig import glb, rigdata

    prep = glb.prepare(creature_glb())
    sk = creature_skeleton()
    doc = rigdata.rig_document(sk, prep.V.min(0), prep.V.max(0), source_file="c.glb", approach={}, skin_source="geometric",
                               files={}, mesh={})
    joints, weights = rigdata.top4(rigdata.geometric_skin(prep.V, sk))
    data, _ = glb.build_rigged_glb(prep, sk, joints, weights, extras={"core_rig": doc})
    return data


def test_rig_service_glb_carries_its_labels():
    from chs_server.bonemap import glbskel

    sk = glbskel.read_skeleton(rigged_creature())
    assert sk.rig_doc and sk.rig_doc["format"] == "core-rig" and sk.names[0] == "j00_hip"
    lab = label(sk.names, sk.parents, sk.positions, rig_doc=sk.rig_doc, bounds=sk.bounds)
    assert lab.method == "topology+rig.json" and lab.map["LeftHand"] == ["j07_l_hand"]


# ---------------------------------------------------------------------------- the service (REST)


def make_client(**env: str):
    from fastapi.testclient import TestClient

    os.environ.update({
        "CHS_MOCK": "true", "CHS_API_KEY": "", "CHS_ADMIN_KEY": "", "CHS_AMARAN_ENABLED": "false",
        "CHS_HA_ENABLED": "false", "CHS_STORE_ENABLED": "false", "CHS_CLEF_ENABLED": "false",
        "CHS_TRACK_ENABLED": "false", "CHS_IMAGE_ENABLED": "false", "CHS_MESH_ENABLED": "false",
        "CHS_RIG_ENABLED": "true", "CHS_RIG_MOCK_DELAY_S": "0.05", "CHS_RIG_MIN_FREE_GB": "0",
        "CHS_BONEMAP_ENABLED": "true", "CHS_DATA_DIR": tempfile.mkdtemp(prefix="clefserver-test-"), **env,
    })
    from chs_server.config import get_settings

    get_settings.cache_clear()
    from chs_server.main import app

    return TestClient(app, client=LOCAL)


def wait_job(tc, service: str, job_id: str, timeout: float = 30) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = tc.get(f"/v1/{service}/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.03)
    raise AssertionError(f"{service} job {job_id} didn't finish: {job}")


@pytest.fixture
def tc():
    with make_client() as client:
        deadline = time.time() + 20
        while client.get("/v1/services/bonemap").json()["state"] != "running" and time.time() < deadline:
            time.sleep(0.05)
        yield client


def upload(tc, data: bytes, params: dict | None = None) -> dict:
    r = tc.post("/v1/bonemap/jobs/form", files={"glb": ("hero.glb", data, "model/gltf-binary")},
                data={"params": json.dumps(params or {})})
    assert r.status_code == 202, r.text
    return wait_job(tc, "bonemap", r.json()["id"])


def test_service_listed_with_its_page(tc):
    s = tc.get("/v1/services/bonemap").json()
    assert s["state"] == "running" and s["ui"] == "/ui/bonemap" and s["health"] == "ok"
    page = tc.get("/ui/bonemap")
    assert page.status_code == 200 and "bonemap" in page.text.lower()
    schema = tc.get("/v1/bonemap/schema").json()
    assert schema["outputs"]["bonemap.json"] == "core-bonemap" and schema["optional_inputs"] == ["rig_json"]
    assert "bone_map" in schema["request"]["properties"]


def test_upload_round_trip(tc):
    from chs_server.motion.formats import load_bonemap

    names, parents, P = human("mixamo", prefix="mixamorig:", arm_angle=45)
    rot = [math.sin(math.pi / 4), 0, 0, math.cos(math.pi / 4)]
    job = upload(tc, skinned_glb(names, parents, P, armature_scale=0.01, armature_rot=rot))
    assert job["status"] == "done", job
    assert job["uris"]["bonemap.json"] == f"core://bonemap/jobs/{job['id']}/bonemap.json"
    bm = load_bonemap(tc.get(job["urls"]["bonemap.json"]).content)
    assert bm.map["LeftLeg"] == ["mixamorig:LeftUpLeg"] and bm.rest["pose"] == "A" and bm.source["method"] == "names:mixamo"
    report = tc.get(job["urls"]["report.json"]).json()
    assert report["needs_review"] is False and len(report["bones"]) == len(names)
    assert job["stats"]["is_humanoid"] and job["stats"]["skeleton_hash"] == bm.skeleton_hash
    # /generate answers with the map itself; data: URLs work as the glb param
    import base64

    url = "data:model/gltf-binary;base64," + base64.b64encode(skinned_glb(names, parents, P)).decode()
    r = tc.post("/v1/bonemap/generate", json={"glb": url})
    assert r.status_code == 200 and r.json()["format"] == "core-bonemap"


def test_not_humanoid_fails_with_its_code_and_keeps_the_report(tc):
    qn, qp, qP = quadruped()
    job = upload(tc, skinned_glb(qn, qp, qP))
    assert job["status"] == "failed" and job["error"]["code"] == "not_humanoid"
    assert "report.json" in job["files"] and "bonemap.json" not in job["files"]
    report = tc.get(job["urls"]["report.json"]).json()
    assert report["is_humanoid"] is False and "legs" in report["reason"]
    r = tc.post("/v1/bonemap/generate", json={"glb": "data:model/gltf-binary;base64," + __import__("base64").b64encode(
        skinned_glb(qn, qp, qP)).decode()})
    assert r.status_code == 502 and r.json()["error"]["code"] == "not_humanoid"


def refused(tc, data: bytes, params: dict | None = None) -> dict:
    r = tc.post("/v1/bonemap/jobs/form", files={"glb": ("hero.glb", data, "model/gltf-binary")},
                data={"params": json.dumps(params or {})})
    assert r.status_code == 400, r.text
    return r.json()["error"]


def test_bad_inputs_are_refused_at_submit(tc):
    assert refused(tc, creature_glb())["code"] == "no_skeleton"
    assert refused(tc, b"not a glb at all, sorry")["code"] == "bad_glb"
    names, parents, P = human("mixamo")
    data = skinned_glb(names, parents, P)
    assert refused(tc, data, {"bone_map": {"LeftArm": ["NoSuchBone"]}})["code"] == "bad_bone_map"
    assert refused(tc, data, {"bone_map": {"LeftElbow": ["LeftArm"]}})["code"] == "bad_bone_map"
    assert tc.get("/v1/bonemap/jobs").json()["jobs"] == []  # nothing was queued
    r = tc.post("/v1/bonemap/jobs", json={"glb": "core://bonemap/jobs/nope/bonemap.json"})
    assert r.status_code == 404
    r = tc.post("/v1/bonemap/jobs", json={"glbb": "x"})
    assert r.status_code == 400


def test_overrides_apply_to_later_jobs_on_the_same_skeleton(tc):
    names, parents, P = human("generic", arm_angle=85)
    data = skinned_glb(names, parents, P)
    first = upload(tc, data)
    assert first["status"] == "done"
    h = first["stats"]["skeleton_hash"]
    assert tc.get(f"/v1/bonemap/overrides/{h}").status_code == 404
    bm = tc.get(first["urls"]["bonemap.json"]).json()
    fixed = dict(bm["map"])
    fixed["Jaw"] = [names[-1]] if names[-1] not in {b for v in fixed.values() for b in v} else []
    spare = next(n for n in names if n not in {b for v in bm["map"].values() for b in v})
    fixed["Jaw"] = [spare]
    r = tc.put(f"/v1/bonemap/overrides/{h}", json={**bm, "map": fixed})
    assert r.status_code == 200 and r.json()["complete"] is True
    assert tc.get("/v1/bonemap/overrides").json()["overrides"][0]["skeleton_hash"] == h
    second = upload(tc, data)
    bm2 = tc.get(second["urls"]["bonemap.json"]).json()
    assert bm2["map"]["Jaw"] == [spare] and bm2["source"]["override"] == "saved" and bm2["confidence"] == 1.0
    third = upload(tc, data, {"use_overrides": False})
    assert "Jaw" not in tc.get(third["urls"]["bonemap.json"]).json()["map"]
    # bad overrides are refused; deleting works
    assert tc.put(f"/v1/bonemap/overrides/{h}", json={"map": {"Elbow": ["x"]}}).status_code == 400
    assert tc.put("/v1/bonemap/overrides/NOT-A-HASH", json={"map": {"Head": ["x"]}}).status_code == 400
    assert tc.delete(f"/v1/bonemap/overrides/{h}").status_code == 200
    assert tc.get(f"/v1/bonemap/overrides/{h}").status_code == 404


def test_a_rig_job_as_input(tc):
    """core://rig/jobs/<id>/rigged.glb straight from the rigging service (mock: a star skeleton, not a humanoid),
    and the rig service's own file format with labels (uploaded)."""
    r = tc.post("/v1/rig/jobs", content=creature_glb(), headers={"Content-Type": "model/gltf-binary"})
    assert r.status_code == 202, r.text
    rig = wait_job(tc, "rig", r.json()["id"])
    assert rig["status"] == "done", rig
    r = tc.post("/v1/bonemap/jobs", json={"glb": f"core://rig/jobs/{rig['id']}/rigged.glb",
                                          "rig_json": f"core://rig/jobs/{rig['id']}/rig.json"})
    assert r.status_code == 202, r.text
    job = wait_job(tc, "bonemap", r.json()["id"])
    assert job["status"] in ("done", "failed")
    report = tc.get(job["urls"]["report.json"]).json()
    assert report["glb"]["rig_labels"] == "rig_json input"
    if job["status"] == "failed":
        assert job["error"]["code"] == "not_humanoid"
    good = upload(tc, rigged_creature())
    assert good["status"] == "done", good
    bm = tc.get(good["urls"]["bonemap.json"]).json()
    assert bm["source"]["method"] == "topology+rig.json" and bm["map"]["LeftArm"] == ["j05_l_shoulder"]


# ---------------------------------------------------------------------------- refine: twist bones, facing -Z, fingers,
# compressed / mesh-less files, and a bone map driving the retargeter


def with_twist_bones(**kw):
    """The generic human with Unreal-style twist bones: leaf children half way along the upper arm, forearm and thigh."""
    names, parents, P = human("generic", **kw)
    keys = _keys(**kw)
    names, parents, P = list(names), list(parents), [list(p) for p in P]
    for s in ("L", "R"):
        for part, nxt in (("upper", "fore"), ("fore", "hand"), ("thigh", "shin")):
            a, b = keys.index(f"{part}.{s}"), keys.index(f"{nxt}.{s}")
            names.append(f"twist_{part}_{s}")
            keys.append(f"twist_{part}.{s}")
            parents.append(a)
            P.append(((np.array(P[a]) + np.array(P[b])) / 2).tolist())
    return names, parents, np.array(P), keys


@pytest.mark.parametrize("arm_angle", [0, 45])
def test_twist_bones_dont_shift_the_arm(arm_angle):
    names, parents, P, keys = with_twist_bones(arm_angle=arm_angle)
    lab = label(names, parents, P)
    assert lab.method.startswith("topology") and lab.is_humanoid, lab.reason
    back = dict(zip(names, keys))
    got = {j: [back[b] for b in lab.map.get(j, [])] for j in lab.map}
    for s, side in (("L", "Left"), ("R", "Right")):
        assert got[f"{side}Shoulder"] == [f"clav.{s}"]
        assert got[f"{side}Arm"] == [f"upper.{s}"] and got[f"{side}ForeArm"] == [f"fore.{s}"]
        assert got[f"{side}Hand"] == [f"hand.{s}"] and got[f"{side}Leg"] == [f"thigh.{s}"]
        assert got[f"{side}HandThumbEnd"] == [f"thumb4.{s}"] and got[f"{side}HandMiddleEnd"] == [f"middle4.{s}"]
    assert f"twist_upper_L" in lab.unused_bones and lab.confidence >= 0.7


def test_fingers_found_by_topology():
    names, parents, P = human("generic")
    back = dict(zip(names, _keys()))
    lab = label(names, parents, P)
    for s, side in (("L", "Left"), ("R", "Right")):
        assert [back[b] for b in lab.map[f"{side}HandThumbEnd"]] == [f"thumb4.{s}"]
        assert [back[b] for b in lab.map[f"{side}HandMiddleEnd"]] == [f"middle4.{s}"]


def test_topology_model_facing_minus_z():
    names, parents, P = human("generic")
    back = dict(zip(names, _keys()))
    lab = label(names, parents, P * np.array([-1, 1, -1]))  # turned 180 degrees: its left is now at -X
    assert lab.is_humanoid and lab.forward == "-Z"
    assert [back[b] for b in lab.map["LeftArm"]] == ["upper.L"] and [back[b] for b in lab.map["RightFoot"]] == ["foot.R"]
    assert any("faces -Z" in n for n in lab.notes)


def _edit_json(data: bytes, edit) -> bytes:
    import struct

    clen = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + clen])
    edit(doc)
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    rest = data[20 + clen:]
    return struct.pack("<III", 0x46546C67, 2, 20 + len(js) + len(rest)) + struct.pack("<II", len(js), 0x4E4F534A) + js + rest


def test_draco_and_mesh_less_glbs_label_fine(tc):
    from chs_server.bonemap import glbskel

    names, parents, P = human("mixamo")
    src = skinned_glb(names, parents, P)

    def draco(doc):
        doc["extensionsUsed"] = doc["extensionsRequired"] = ["KHR_draco_mesh_compression"]
        prim = doc["meshes"][0]["primitives"][0]
        prim["extensions"] = {"KHR_draco_mesh_compression": {"bufferView": 0, "attributes": {"POSITION": 0}}}
        for k in prim["attributes"].values():
            doc["accessors"][k].pop("bufferView", None)

    def meshless(doc):
        doc["nodes"] = [n for n in doc["nodes"] if "mesh" not in n]
        doc["scenes"] = [{"nodes": [0]}]
        doc.pop("meshes")

    for edit in (draco, meshless):
        data = _edit_json(src, edit)
        sk = glbskel.read_skeleton(data)
        assert sk.names == names and (sk.bounds is not None) == (edit is draco)
        job = upload(tc, data)
        assert job["status"] == "done" and job["stats"]["method"] == "names:mixamo", job


def test_a_bonemap_drives_the_retargeter():
    """label -> retarget: a SOMA arm raise and thigh swing come out on the character's own bones, for a Mixamo
    rig in A pose under a scaled, turned Armature and for a Puppeteer-style rig with the arms down."""
    solve = pytest.importorskip("chs_server.retarget.solve")
    glbio = pytest.importorskip("chs_server.retarget.glbio")
    from chs_server.bonemap import glbskel
    from chs_server.bonemap.label import label_skeleton
    from chs_server.motion import formats

    pos, rot = formats.default_soma_rest()
    J = {n: i for i, n in enumerate(formats.SOMA30_JOINTS)}
    lr = np.tile(rot[None], (3, 1, 1)).astype(np.float64)
    lr[1, J["LeftArm"]] = solve.qaxis(np.array([0, 0, 1.0]), math.radians(80))
    lr[2, J["LeftLeg"]] = solve.qaxis(np.array([1.0, 0, 0]), math.radians(-40))
    m = formats.Motion(fps=30, joint_names=list(formats.SOMA30_JOINTS), parents=list(formats.SOMA30_PARENTS),
                       rest_local_pos=pos, rest_local_rot=rot, local_rot=lr.astype(np.float32),
                       root_pos=np.tile(pos[0], (3, 1)).astype(np.float32))
    soma = formats.fk_world(m)[0]
    rot90 = [math.sin(math.pi / 4), 0, 0, math.cos(math.pi / 4)]
    n1, p1, P1 = human("mixamo", prefix="mixamorig:", arm_angle=45)
    n2, p2, P2 = puppeteer_arms_down()
    for data in (skinned_glb(n1, p1, P1, armature_scale=0.01, armature_rot=rot90), skinned_glb(n2, p2, P2)):
        skb = glbskel.read_skeleton(data)
        bm = label_skeleton(skb.names, skb.parents, skb.positions, bounds=skb.bounds)
        sk = glbio.skeleton_from_glb(glbio.read_glb(data))
        rt = solve.Retargeter(sk, bm.to_dict(), pos, rot)
        ht, out = rt.solve_frames(lr, m.root_pos)
        lt = np.broadcast_to(sk.rest_t, (3, len(sk), 3)).copy()
        lt[:, rt.hips] = ht
        _, _, wp = sk.fk(out, lt)
        for t, a, b in ((0, "LeftArm", "LeftForeArm"), (1, "LeftArm", "LeftForeArm"), (1, "RightArm", "RightForeArm"),
                        (2, "LeftLeg", "LeftShin")):
            c = wp[t, sk.index[bm.map[b][0]]] - wp[t, sk.index[bm.map[a][0]]]
            s = soma[t, J[b]] - soma[t, J[a]]
            cos = float(c @ s / np.linalg.norm(c) / np.linalg.norm(s))
            assert cos > 0.999, (bm.source, t, a, cos)


def test_convention_is_only_named_when_its_marks_are_there():
    names, parents, P = human("unreal")
    names = ["hips" if n == "pelvis" else n for n in names]  # l_/r_ style names with a "hips": not Mixamo
    lab = label(names, parents, P)
    assert lab.is_humanoid and lab.method == "names:generic"
