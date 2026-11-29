"""The shared motion formats: core-motion, core-posekeys, core-bonemap, BVH export and quaternion maths."""

from __future__ import annotations

import io
import json
import re

import numpy as np
import pytest

from chs_server.motion import formats as F
from chs_server.motion.formats import FormatError


def random_quats(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return F.quat_normalize(rng.normal(size=shape + (4,))).astype(np.float32)


def walk(frames: int = 20, fps: float = 30.0, seed: int = 0) -> F.Motion:
    """A SOMA motion with random-ish (but smooth) joint rotations walking along +Z."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, frames)[:, None]
    axes = rng.normal(size=(1, 30, 3))
    rot = F.quat_from_axis_angle(np.broadcast_to(axes, (frames, 30, 3)), 0.4 * np.sin(6 * t) + 0.1)
    root = np.stack([np.zeros(frames), np.full(frames, 0.95), np.linspace(0, 1.2, frames)], axis=-1)
    contacts = (np.sin(np.arange(frames))[:, None] > 0).repeat(4, axis=1).astype(np.float32)
    return F.soma_motion(rot, root, fps, foot_contacts=contacts, meta={"source": "test", "seed": seed})


# ---------------------------------------------------------------------------- skeleton and quaternions


def test_soma_skeleton():
    assert len(F.SOMA30_JOINTS) == 30 and len(F.SOMA30_PARENTS) == 30
    p = dict(zip(F.SOMA30_JOINTS, F.SOMA30_PARENTS))
    name = lambda j: F.SOMA30_JOINTS[p[j]]  # noqa: E731
    assert p["Hips"] == -1
    assert name("LeftShoulder") == "Chest" and name("RightHandThumbEnd") == "RightHand"
    assert name("LeftLeg") == "Hips" and name("RightToeBase") == "RightFoot" and name("Jaw") == "Head"
    F.validate_parents(np.array(F.SOMA30_PARENTS), 30)
    assert all(j in F.SOMA30_INDEX for j in F.CONTACT_JOINTS)


def test_quaternion_helpers():
    rng = np.random.default_rng(1)
    q = random_quats(rng, 50)
    v = rng.normal(size=(50, 3))
    # rotate == matrix product, and matrix round trip (up to sign)
    np.testing.assert_allclose(F.quat_rotate(q, v), np.einsum("nij,nj->ni", F.quat_to_matrix(q), v), atol=1e-5)
    back = F.quat_from_matrix(F.quat_to_matrix(q))
    np.testing.assert_allclose(np.abs(np.sum(back * q, axis=-1)), 1.0, atol=1e-5)
    # composition and conjugate
    a, b = random_quats(rng, 50), random_quats(rng, 50)
    np.testing.assert_allclose(F.quat_rotate(F.quat_mul(a, b), v), F.quat_rotate(a, F.quat_rotate(b, v)), atol=1e-5)
    np.testing.assert_allclose(F.quat_mul(a, F.quat_conj(a)), np.tile([0, 0, 0, 1.0], (50, 1)), atol=1e-6)
    # axis-angle: 90 degrees about +Y takes +Z to +X
    qy = F.quat_from_axis_angle(np.array([0, 1.0, 0]), np.pi / 2)
    np.testing.assert_allclose(F.quat_rotate(qy, np.array([0, 0, 1.0])), [1, 0, 0], atol=1e-6)
    # between, including opposite vectors
    u, w = rng.normal(size=(50, 3)), rng.normal(size=(50, 3))
    got = F.quat_rotate(F.quat_between(u, w), u / np.linalg.norm(u, axis=-1, keepdims=True))
    np.testing.assert_allclose(got, w / np.linalg.norm(w, axis=-1, keepdims=True), atol=1e-5)
    np.testing.assert_allclose(F.quat_rotate(F.quat_between([0, 1.0, 0], [0, -1.0, 0]), [0, 1.0, 0]), [0, -1, 0], atol=1e-6)
    # slerp: ends, midpoint angle, shortest arc
    s0, s1 = F.quat_slerp(a, b, 0.0), F.quat_slerp(a, b, 1.0)
    np.testing.assert_allclose(np.abs(np.sum(s0 * a, -1)), 1, atol=1e-5)
    np.testing.assert_allclose(np.abs(np.sum(s1 * b, -1)), 1, atol=1e-5)
    q0 = np.array([0, 0, 0, 1.0])
    q90 = F.quat_from_axis_angle(np.array([1.0, 0, 0]), np.pi / 2)
    mid = F.quat_slerp(q0, -q90, 0.5)  # -q90 is the same rotation: still 45 degrees
    np.testing.assert_allclose(np.abs(mid), F.quat_from_axis_angle(np.array([1.0, 0, 0]), np.pi / 4), atol=1e-6)
    # per-frame t lines up with leading axes
    many = F.quat_slerp(np.tile(q0, (3, 2, 1)), np.tile(q90, (3, 2, 1)), np.array([0, 0.5, 1]))
    assert many.shape == (3, 2, 4)


# ---------------------------------------------------------------------------- core-motion


def test_motion_round_trip(tmp_path):
    m = walk()
    path = tmp_path / "walk.npz"
    F.save_motion(path, m)
    assert path.exists() and not (tmp_path / "walk.npz.npz").exists()
    back = F.load_motion(path)
    assert back.num_frames == 20 and back.fps == 30.0 and back.joint_names == list(F.SOMA30_JOINTS)
    np.testing.assert_array_equal(back.local_rot, m.local_rot)
    np.testing.assert_array_equal(back.root_pos, m.root_pos)
    np.testing.assert_array_equal(back.foot_contacts, m.foot_contacts)
    np.testing.assert_array_equal(back.segments, [[0, 20]])
    assert back.meta == {"source": "test", "seed": 0}
    assert back.local_rot.dtype == np.float32 and back.parents.dtype == np.int32
    # bytes and file objects work too
    assert F.load_motion(F.motion_bytes(m)).num_frames == 20
    with np.load(path) as z:
        assert str(z["format"]) == "core-motion" and int(z["version"]) == 1
        assert json.loads(str(z["meta"]))["seed"] == 0


def _write_npz(tmp_path, **changes):
    m = walk(5)
    buf = io.BytesIO()
    F.save_motion(buf, m)
    with np.load(io.BytesIO(buf.getvalue())) as z:
        data = {k: z[k] for k in z.files}
    data.update(changes)
    for k in [k for k, v in changes.items() if v is None]:
        data.pop(k)
    path = tmp_path / "bad.npz"
    with open(path, "wb") as f:
        np.savez(f, **data)
    return path


@pytest.mark.parametrize("changes, message", [
    ({"format": np.array("other")}, "format"),
    ({"version": np.array(2)}, "version"),
    ({"local_rot": None}, "missing"),
    ({"local_rot": np.ones((5, 30, 4), dtype=np.float32)}, "unit length"),
    ({"local_rot": F.quat_normalize(np.ones((5, 30, 4)))}, "float32"),
    ({"local_rot": np.ones((5, 29, 4), dtype=np.float32) / 2}, "shape"),
    ({"root_pos": np.full((5, 3), np.nan, dtype=np.float32)}, "NaN"),
    ({"foot_contacts": np.full((5, 4), 2.0, dtype=np.float32)}, "between 0 and 1"),
    ({"segments": np.array([[0, 9]], dtype=np.int32)}, "segments"),
    ({"parents": np.array([-1] + [5] * 29, dtype=np.int32)}, "parent"),
    ({"meta": np.array("{not json")}, "meta"),
])
def test_motion_validation(tmp_path, changes, message):
    path = _write_npz(tmp_path, **changes)
    with pytest.raises(FormatError, match=message):
        F.load_motion(path)


def test_not_a_motion_file(tmp_path):
    (tmp_path / "x.npz").write_bytes(b"hello")
    with pytest.raises(FormatError):
        F.load_motion(tmp_path / "x.npz")
    with pytest.raises(FileNotFoundError):
        F.load_motion(tmp_path / "missing.npz")
    with pytest.raises(FormatError):
        F.validate_motion(F.soma_motion(np.zeros((0, 30, 4)), np.zeros((0, 3)), 30))


def test_fk_rest_pose():
    rest_pos, rest_rot = F.default_soma_rest()
    world, wrot = F.rest_world(rest_pos, rest_rot)
    idx = F.SOMA30_INDEX
    assert 1.5 < world[idx["Head"], 1] < world[idx["LeftEye"], 1] < 1.7  # eyes ~10 cm below the top of a 1.75 m head
    assert abs(world[idx["LeftToeBase"], 1]) < 0.03 and abs(world[idx["RightFoot"], 1] - 0.08) < 0.03
    assert world[idx["LeftHand"], 0] > 0.5 and world[idx["RightHand"], 0] < -0.5  # left is +X, T-pose arms
    assert world[idx["LeftToeBase"], 2] > world[idx["LeftFoot"], 2]  # toes point forward (+Z)
    np.testing.assert_allclose(world[:, 0], -world[[F.SOMA30_INDEX[n.replace("Left", "Right")] if n.startswith("Left")
                                                    else F.SOMA30_INDEX[n.replace("Right", "Left")] if n.startswith("Right")
                                                    else i for i, n in enumerate(F.SOMA30_JOINTS)], 0], atol=1e-6)
    np.testing.assert_allclose(wrot, np.tile([0, 0, 0, 1.0], (30, 1)))


def test_fk_rotations():
    rest_pos, rest_rot = F.default_soma_rest()
    rot = np.tile(rest_rot, (2, 1, 1))
    # frame 1: the whole body turned 90 degrees about +Y, left arm raised 90 degrees about +Z
    rot[1, 0] = F.quat_from_axis_angle(np.array([0, 1.0, 0]), np.pi / 2)
    rot[1, F.SOMA30_INDEX["LeftArm"]] = F.quat_from_axis_angle(np.array([0, 0, 1.0]), np.pi / 2)
    root = np.array([[0, 0.95, 0], [1.0, 0.95, 2.0]])
    pos, wrot = F.fk_world(F.soma_motion(rot, root, 30))
    i = F.SOMA30_INDEX
    np.testing.assert_allclose(pos[1, 0], [1.0, 0.95, 2.0], atol=1e-6)
    # turning +X towards -Z: the left shoulder is now on -Z of the hips
    assert pos[1, i["LeftShoulder"], 2] < 2.0 - 0.03
    # the left arm points up: hand above the arm root by the arm's length
    arm = pos[1, i["LeftHand"]] - pos[1, i["LeftArm"]]
    np.testing.assert_allclose(arm, [0, 0.54, 0], atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(wrot, axis=-1), 1, atol=1e-5)


def test_resample_and_concat():
    m = walk(31, fps=30)
    m.segments = np.array([[0, 10], [10, 31]], dtype=np.int32)
    r = F.resample(m, 60)
    assert r.fps == 60 and r.num_frames == 61
    np.testing.assert_allclose(r.local_rot[::2], m.local_rot, atol=1e-5)  # original frames are kept
    np.testing.assert_allclose(r.root_pos[1], (m.root_pos[0] + m.root_pos[1]) / 2, atol=1e-6)
    np.testing.assert_array_equal(r.segments, [[0, 20], [20, 61]])
    F.validate_motion(r)
    d = F.resample(m, 10)
    assert d.num_frames == 11 and d.segments[-1, 1] == 11
    np.testing.assert_allclose(d.local_rot[1], m.local_rot[3], atol=1e-5)

    b = walk(12, fps=60, seed=3)
    c = F.concat(m, b)
    assert c.fps == 30 and c.num_frames == 31 + 6
    np.testing.assert_array_equal(c.segments, [[0, 10], [10, 31], [31, 37]])
    assert c.meta == m.meta
    F.validate_motion(c)
    other = walk(5)
    other.joint_names = list(reversed(other.joint_names))
    with pytest.raises(FormatError, match="skeleton"):
        F.concat(m, other)


def _parse_bvh(text: str):
    head, motion = text.split("MOTION\n")
    channels = [int(n) for n in re.findall(r"CHANNELS (\d+)", head)]
    names = re.findall(r"(?:ROOT|JOINT) (\S+)", head)
    offsets = [list(map(float, o.split())) for o in re.findall(r"OFFSET ([^\n]+)", head)]
    lines = motion.strip().splitlines()
    frames = int(lines[0].split(":")[1])
    frame_time = float(lines[1].split(":")[1])
    values = np.array([list(map(float, line.split())) for line in lines[2:]])
    return names, channels, offsets, frames, frame_time, values, head


def test_bvh_export():
    m = walk(8, fps=30)
    names, channels, offsets, frames, frame_time, values, head = _parse_bvh(F.motion_to_bvh(m))
    assert set(names) == set(F.SOMA30_JOINTS) and names[0] == "Hips"
    assert sum(channels) == 6 + 3 * 29 and channels[0] == 6
    assert frames == 8 and abs(frame_time - 1 / 30) < 1e-6 and values.shape == (8, sum(channels))
    assert head.count("End Site") == sum(1 for j in range(30) if j not in F.SOMA30_PARENTS)
    assert "Zrotation Yrotation Xrotation" in head
    np.testing.assert_allclose(values[:, :3], m.root_pos, atol=1e-5)
    np.testing.assert_allclose(offsets[0], [0, 0, 0])  # the root's position channels are absolute
    # the ZYX angles rebuild the rotations
    order = [F.SOMA30_INDEX[n] for n in names]
    angles = np.radians(values[:, 3:].reshape(8, 30, 3))
    z = F.quat_from_axis_angle(np.array([0, 0, 1.0]), angles[..., 0])
    y = F.quat_from_axis_angle(np.array([0, 1.0, 0]), angles[..., 1])
    x = F.quat_from_axis_angle(np.array([1.0, 0, 0]), angles[..., 2])
    rebuilt = F.quat_mul(z, F.quat_mul(y, x))
    dots = np.abs(np.sum(rebuilt * m.local_rot[:, order], axis=-1))
    np.testing.assert_allclose(dots, 1.0, atol=1e-4)
    assert "OFFSET 0.000000 -40.000000 0.000000" in F.motion_to_bvh(m, scale=100)  # LeftFoot, in cm
    assert "OFFSET 0.000000 0.000000 0.000000" not in head.split("\n", 4)[4]  # End Sites point along their bone


def _bvh_world(text: str) -> tuple[list[str], np.ndarray]:
    """A small independent BVH reader: joint names and world positions (T, J, 3) by its own FK."""
    head, motion = text.split("MOTION\n")
    names, parents, offsets, stack, in_end = [], [], [], [], False
    for line in head.splitlines():
        tok = line.split()
        if not tok:
            continue
        if tok[0] in ("ROOT", "JOINT"):
            names.append(tok[1])
            parents.append(stack[-1] if stack else -1)
        elif tok[0] == "End":
            in_end = True
        elif tok[0] == "OFFSET" and not in_end:
            offsets.append([float(v) for v in tok[1:4]])
        elif tok[0] == "{" and not in_end:
            stack.append(len(names) - 1)
        elif tok[0] == "}":
            if in_end:
                in_end = False
            else:
                stack.pop()
    values = np.array([list(map(float, line.split())) for line in motion.strip().splitlines()[2:]])
    t = len(values)
    angles = np.radians(values[:, 3:].reshape(t, len(names), 3))
    z = F.quat_from_axis_angle(np.array([0, 0, 1.0]), angles[..., 0])
    y = F.quat_from_axis_angle(np.array([0, 1.0, 0]), angles[..., 1])
    x = F.quat_from_axis_angle(np.array([1.0, 0, 0]), angles[..., 2])
    local = F.quat_mul(z, F.quat_mul(y, x))
    pos = np.zeros((t, len(names), 3))
    rot = np.zeros((t, len(names), 4))
    for j, p in enumerate(parents):
        if p < 0:
            pos[:, j] = np.array(offsets[j]) + values[:, :3]
            rot[:, j] = local[:, j]
        else:
            rot[:, j] = F.quat_mul(rot[:, p], local[:, j])
            pos[:, j] = pos[:, p] + F.quat_rotate(rot[:, p], np.broadcast_to(offsets[j], (t, 3)))
    return names, pos


def test_bvh_parses_back_to_the_same_pose():
    m = walk(12, seed=4)
    names, pos = _bvh_world(F.motion_to_bvh(m))
    world, _ = F.fk_world(m)
    order = [F.SOMA30_INDEX[n] for n in names]
    np.testing.assert_allclose(pos, world[:, order], atol=1e-4)


# ---------------------------------------------------------------------------- core-posekeys


def test_posekeys_round_trip(tmp_path):
    q = random_quats(np.random.default_rng(2), 30)
    doc = {"format": "core-posekeys", "version": 1, "skeleton": "soma30", "keys": [
        {"pose": {"library": "idle"}, "at": [0, 0], "facing_deg": 0},
        {"pose": {"motion": "core://kimodo/jobs/ab12/motion.npz", "t": 1.5}, "at": [2, 1], "facing_deg": 90,
         "hold_s": 0.5, "t": 3.0, "label": "wave"},
        {"pose": {"inline": F.encode_inline_pose(q)}, "at": [3.5, 3], "facing_deg": -45},
    ]}
    pk = F.load_posekeys(doc)
    assert [k.source for k in pk.keys] == ["library", "motion", "inline"]
    assert pk.keys[1].hold_s == 0.5 and pk.keys[1].t == 3.0 and pk.keys[1].extra == {"label": "wave"}
    np.testing.assert_array_equal(pk.keys[2].inline_quats(), q)
    F.save_posekeys(tmp_path / "keys.json", pk)
    again = F.load_posekeys(tmp_path / "keys.json")
    assert again.to_dict() == pk.to_dict()
    assert F.load_posekeys(json.dumps(doc)).keys[0].pose == {"library": "idle"}


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(format="x"), "format"),
    (lambda d: d.update(version=2), "version"),
    (lambda d: d.update(skeleton="smpl"), "skeleton"),
    (lambda d: d.update(keys=[]), "at least one"),
    (lambda d: d["keys"][0].update(pose={"library": "a", "inline": "b"}), "exactly one"),
    (lambda d: d["keys"][0].update(pose={"motion": "http://x/y.npz", "t": 0}), "core://"),
    (lambda d: d["keys"][0].update(pose={"motion": "core://a/jobs/b/c.npz"}), "required"),
    (lambda d: d["keys"][0].update(pose={"inline": "AAAA"}), "bytes"),
    (lambda d: d["keys"][0].update(pose={"library": "idle", "frame": -1}), "frame"),
    (lambda d: d["keys"][0].update(at=[1]), r"\[x, z\]"),
    (lambda d: d["keys"][0].update(at=[1, "a"]), "number"),
    (lambda d: d["keys"][0].update(hold_s=-1), "at least"),
    (lambda d: (d["keys"][0].update(t=2.0), d["keys"][1].update(t=1.0)), "earlier"),
])
def test_posekeys_validation(change, message):
    doc = {"format": "core-posekeys", "version": 1, "skeleton": "soma30",
           "keys": [{"pose": {"library": "idle"}, "at": [0, 0], "facing_deg": 0},
                    {"pose": {"library": "walk", "frame": 3}, "at": [1, 0], "facing_deg": 0}]}
    change(doc)
    with pytest.raises(FormatError, match=message):
        F.load_posekeys(doc)


def test_inline_pose_rejects_bad_quats():
    with pytest.raises(FormatError):
        F.encode_inline_pose(np.ones((30, 4)))
    with pytest.raises(FormatError):
        F.decode_inline_pose(F.encode_inline_pose(np.tile([0, 0, 0, 1.0], (30, 1)))[:-8])


# ---------------------------------------------------------------------------- core-bonemap


def bonemap_doc() -> dict:
    return {"format": "core-bonemap", "version": 1, "skeleton": "soma30",
            "skeleton_hash": F.skeleton_hash(["root", "spine_01", "spine_02", "spine_03"], [-1, 0, 1, 2]),
            "map": {"Hips": ["root"], "Spine1": ["spine_01"], "Spine2": ["spine_02", "spine_03"]},
            "unmapped": ["Jaw"], "rest": {"pose": "A", "arm_angle_deg": 45},
            "scale": {"leg_length": 0.8, "soma_leg_length": 0.95, "ratio": 0.8421}, "up": "+Y", "forward": "+Z",
            "is_humanoid": True, "confidence": 0.9, "notes": ["guessed by name"], "source": {"glb": "hero.glb"}}


def test_bonemap_round_trip(tmp_path):
    bm = F.load_bonemap(bonemap_doc())
    assert bm.bones_for("Spine2") == ["spine_02", "spine_03"] and bm.joint_for("spine_03") == "Spine2"
    assert bm.joint_for("nope") is None and bm.joints_for("nope") == [] and bm.rest["pose"] == "A"
    F.save_bonemap(tmp_path / "map.json", bm)
    again = F.load_bonemap(tmp_path / "map.json")
    assert again.to_dict() == bm.to_dict() == bonemap_doc() | {"scale": bm.scale}


def test_bonemap_bone_shared_by_joints():
    """A short neck: one GLB bone plays both SOMA neck joints (and a joint may still spread over several bones)."""
    doc = bonemap_doc()
    doc["map"].update(Neck1=["neck"], Neck2=["neck"], Chest=["spine_03"])
    bm = F.load_bonemap(doc)
    assert bm.joints_for("neck") == ["Neck1", "Neck2"] and bm.joint_for("neck") == "Neck1"
    assert bm.joints_for("spine_03") == ["Spine2", "Chest"] and bm.bones_for("Spine2") == ["spine_02", "spine_03"]
    assert F.load_bonemap(bm.to_dict()).to_dict() == bm.to_dict()


def test_skeleton_hash():
    h = F.skeleton_hash(["a", "b"], [-1, 0])
    assert h == F.skeleton_hash(("a", "b"), np.array([-1, 0])) and len(h) == 40
    assert h != F.skeleton_hash(["a", "b"], [-1, -1]) and h != F.skeleton_hash(["b", "a"], [-1, 0])


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(format="core-motion"), "format"),
    (lambda d: d.pop("skeleton_hash"), "skeleton_hash"),
    (lambda d: d["map"].update(Tail=["tail"]), "SOMA-30"),
    (lambda d: d["map"].update(Spine1=[]), "non-empty"),
    (lambda d: d["map"].update(Chest=["spine_03", "spine_03"]), "twice"),
    (lambda d: d["map"].update(Chest="spine_03"), "non-empty list"),
    (lambda d: d.update(unmapped=["Hips"]), "both mapped"),
    (lambda d: d.update(rest={"pose": "Y"}), "rest.pose"),
    (lambda d: d["scale"].update(ratio=0), "positive"),
    (lambda d: d.update(up="+Z"), "axes"),
    (lambda d: d.update(confidence=1.5), "confidence"),
    (lambda d: d.update(is_humanoid="yes"), "is_humanoid"),
])
def test_bonemap_validation(change, message):
    doc = bonemap_doc()
    change(doc)
    with pytest.raises(FormatError, match=message):
        F.load_bonemap(doc)
