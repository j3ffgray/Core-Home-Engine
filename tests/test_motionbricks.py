"""The MotionBricks service end to end, with the worker process in mock mode (no GPU, no MotionBricks).

The worker really is started as a separate process and spoken to over HTTP, exactly as with MotionBricks;
only its insides are fake (procedural motion between the key poses). The adapter's space conversions are
tested on their own with a made-up runtime skeleton.
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chs_server.motion import formats

LOCAL = ("127.0.0.1", 50000)
J = len(formats.SOMA30_JOINTS)


@pytest.fixture(autouse=True)
def _restore_env():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def make_client(**env: str) -> TestClient:
    os.environ.update({
        "CHS_MOCK": "true", "CHS_API_KEY": "", "CHS_ADMIN_KEY": "", "CHS_AMARAN_ENABLED": "false",
        "CHS_HA_ENABLED": "false", "CHS_STORE_ENABLED": "false", "CHS_CLEF_ENABLED": "false",
        "CHS_TRACK_ENABLED": "false", "CHS_IMAGE_ENABLED": "false", "CHS_MESH_ENABLED": "false",
        "CHS_MOTIONBRICKS_ENABLED": "true", "CHS_MOTIONBRICKS_MOCK_DELAY_S": "0.1",
        "CHS_DATA_DIR": tempfile.mkdtemp(prefix="clefserver-test-"), **env,
    })
    from chs_server.config import get_settings

    get_settings.cache_clear()
    from chs_server.main import app

    return TestClient(app, client=LOCAL)


def wait_ready(tc: TestClient, timeout: float = 20) -> dict:
    deadline = time.time() + timeout
    s = {}
    while time.time() < deadline:
        s = tc.get("/v1/services/motionbricks").json()
        if s["state"] == "running" and s["health"] == "ok":
            return s
        time.sleep(0.05)
    raise AssertionError(f"motionbricks never became ready: {s}")


@pytest.fixture
def tc():
    with make_client() as client:
        wait_ready(client)
        yield client


def run_job(tc: TestClient, body: dict, timeout: float = 20) -> dict:
    r = tc.post("/v1/motionbricks/jobs", json=body)
    assert r.status_code == 202, r.text
    job_id = r.json()["id"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = tc.get(f"/v1/motionbricks/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.03)
    raise AssertionError(f"job {job_id} didn't finish: {job}")


def motion_of(tc: TestClient, job: dict) -> formats.Motion:
    r = tc.get(job["urls"]["motion.npz"])
    assert r.status_code == 200
    return formats.load_motion(io.BytesIO(r.content))


def yaw(q) -> float:
    from chs_server.motionbricks import synth

    return float(synth.yaw_of(np.asarray(q, dtype=np.float64)))


def library_pose(name: str) -> np.ndarray:
    from chs_server.motionbricks.library import builtin_poses

    return builtin_poses()[name][0]


def same_body(a, b, tol: float = 1e-3) -> bool:
    """Same joint rotations below the root (the root is placed and turned)."""
    a, b = np.asarray(a, np.float64)[1:], np.asarray(b, np.float64)[1:]
    return bool(np.all(np.abs(np.sum(a * b, axis=-1)) > 1 - tol))


KEYS = [{"pose": {"library": "idle"}, "at": [0, 0], "facing_deg": 0},
        {"pose": {"library": "crouch"}, "at": [2, 1], "facing_deg": 90, "hold_s": 0.5},
        {"pose": {"library": "arms_up"}, "at": [3, 3], "facing_deg": 180}]


# ---------------------------------------------------------------------------- the service


def test_service_listed_page_and_schema(tc):
    s = tc.get("/v1/services/motionbricks").json()
    assert s["name"] == "MotionBricks" and s["ui"] == "/ui/motionbricks"
    assert s["details"]["mock"] is True and s["details"]["worker"]["alive"] is True
    page = tc.get("/ui/motionbricks")
    assert page.status_code == 200 and "MotionBricks" in page.text
    schema = tc.get("/v1/motionbricks/schema").json()
    assert schema["stages"] == ["plan", "generate", "export"]
    assert set(schema["file_inputs"]) == {"keys", "start"} and schema["main_file"] == "motion.npz"
    assert schema["outputs"]["motion.npz"] == "core-motion"
    assert "timeline" in schema["request"]["properties"] and "segment_tokens" in schema["request"]["properties"]


def test_keys_mode_hits_the_keys(tc):
    job = run_job(tc, {"mode": "keys", "keys": KEYS})
    assert job["status"] == "done", job
    assert {"motion.npz", "motion.bvh", "contacts.json", "plan.json"} <= set(job["files"])
    m = motion_of(tc, job)
    formats.validate_motion(m)
    assert m.fps == 30 and m.joint_names == list(formats.SOMA30_JOINTS) and len(m.segments) == 3
    assert m.meta["source"] == "motionbricks" and m.meta["evaluation_only"] is False
    # each segment is 24..64 generated frames (+ holds) and ends on its key's pose
    for i, ((start, end), key) in enumerate(zip(m.segments, KEYS)):
        frame = end - 1
        assert same_body(m.local_rot[frame], library_pose(key["pose"]["library"])), i
        assert np.allclose(m.root_pos[frame][[0, 2]], key["at"], atol=1e-3), (i, m.root_pos[frame])
        assert abs(((yaw(m.local_rot[frame, 0]) - key["facing_deg"]) + 180) % 360 - 180) < 0.5
        if i:
            moved = end - start - round(key.get("hold_s", 0) * 30)
            assert 24 <= moved <= 64 and moved % 4 == 0
    # held frames stay on the key
    s1, e1 = m.segments[1]
    assert np.allclose(m.root_pos[e1 - 15:e1], m.root_pos[e1 - 1], atol=1e-6)
    # the root ends at the last key's placement
    assert np.allclose(m.root_pos[-1][[0, 2]], [3, 3], atol=1e-3)
    assert m.meta["key_frames"][-1] == m.num_frames - 1
    contacts = tc.get(job["urls"]["contacts.json"]).json()
    assert contacts["frames"] == m.num_frames and contacts["joints"] == list(formats.CONTACT_JOINTS)
    assert len(contacts["contacts"]) == m.num_frames and len(contacts["contacts"][0]) == 4
    bvh = tc.get(job["urls"]["motion.bvh"]).text
    assert bvh.startswith("HIERARCHY") and f"Frames: {m.num_frames}" in bvh
    plan = tc.get(job["urls"]["plan.json"]).json()
    assert [k["at"] for k in plan["keys"]] == [[0, 0], [2, 1], [3, 3]]


def test_keys_with_times_fix_segment_lengths(tc):
    keys = [{"pose": {"library": "idle"}, "at": [0, 0]},
            {"pose": {"library": "crouch"}, "at": [1, 0], "t": 1.6},          # 48 frames: one generation
            {"pose": {"library": "idle"}, "at": [1, 0], "t": 4.0}]           # 72 frames: wait 8, then 64
    m = motion_of(tc, run_job(tc, {"mode": "keys", "keys": keys}))
    ends = [int(e) for _, e in m.segments]
    assert ends[1] - 1 == 48 and ends[2] - 1 == 120


def test_keys_from_upload_and_data_uri_inline_and_motion_sources(tc):
    first = run_job(tc, {"mode": "keys", "keys": KEYS})
    m1 = motion_of(tc, first)
    uri = first["uris"]["motion.npz"]
    inline = formats.encode_inline_pose(library_pose("arms_up"))
    keys = {"format": "core-posekeys", "version": 1, "skeleton": "soma30",
            "keys": [{"pose": {"motion": uri, "t": 1.0}, "at": [0, 0], "facing_deg": 45},
                     {"pose": {"inline": inline}, "at": [-1, 2], "facing_deg": -90}]}
    data_uri = "data:application/json;base64," + base64.b64encode(json.dumps(keys).encode()).decode()
    job = run_job(tc, {"mode": "keys", "keys": data_uri})
    assert job["status"] == "done", job
    m = motion_of(tc, job)
    assert same_body(m.local_rot[0], m1.local_rot[30])  # the motion's frame at t = 1 s
    assert same_body(m.local_rot[-1], library_pose("arms_up"))
    assert np.allclose(m.root_pos[-1][[0, 2]], [-1, 2], atol=1e-3)
    # the same keys as a multipart upload
    r = tc.post("/v1/motionbricks/jobs/form", data={"params": json.dumps({"mode": "keys"})},
                files={"keys": ("keys.json", json.dumps(keys).encode(), "application/json")})
    assert r.status_code == 202, r.text


def test_continue_from_a_previous_job(tc):
    first = run_job(tc, {"mode": "keys", "keys": KEYS})
    m1 = motion_of(tc, first)
    keys = [{"pose": {"library": "idle"}, "at": [5, 3], "facing_deg": 0}]
    job = run_job(tc, {"mode": "keys", "keys": keys, "start": first["uris"]["motion.npz"]})
    assert job["status"] == "done", job
    m2 = motion_of(tc, job)
    assert m2.meta["continues"] == first["uris"]["motion.npz"]
    # it picks up where the first ended: a small first step, then on to the new key
    assert np.linalg.norm(m2.root_pos[0] - m1.root_pos[-1]) < 0.1
    assert np.allclose(m2.root_pos[-1][[0, 2]], [5, 3], atol=1e-3)
    joined = formats.concat(m1, m2)
    assert joined.num_frames == m1.num_frames + m2.num_frames


def test_locomotion_timeline(tc):
    timeline = [{"t": 0, "speed": 1.5, "heading_deg": 0}, {"t": 2, "speed": 1.5, "heading_deg": 90},
                {"t": 3, "speed": 0.0, "heading_deg": 90}]
    job = run_job(tc, {"mode": "timeline", "timeline": timeline, "duration_s": 4, "start_at": [1, 1]})
    assert job["status"] == "done", job
    m = motion_of(tc, job)
    assert m.num_frames == 120 and m.meta["mode"] == "locomotion" and len(m.segments) >= 2
    assert np.allclose(m.root_pos[0][[0, 2]], [1, 1], atol=0.1)
    travelled = m.root_pos[-1] - m.root_pos[0]
    assert travelled[2] > 1.0 and travelled[0] > 0.5  # forward along +Z, then turned towards +X
    assert abs(yaw(m.local_rot[-1, 0]) - 90) < 10
    step = np.linalg.norm(np.diff(m.root_pos[:, [0, 2]], axis=0), axis=1)
    assert step.max() < 2.0 / 30 and step[-10:].max() < 0.02  # smooth, and it slowed to a stop
    assert m.foot_contacts.min() == 0 and m.foot_contacts.max() == 1  # stepping


def test_primitives_and_bad_requests(tc):
    job = run_job(tc, {"mode": "primitives", "primitives": [{"name": "squat", "at": [1, 0], "facing_deg": 90},
                                                            {"name": "reach_up", "at": [1, 2]}]})
    assert job["status"] == "done", job
    m = motion_of(tc, job)
    assert len(m.segments) == 4
    assert same_body(m.local_rot[m.segments[0][1] - 1], library_pose("crouch"))
    assert same_body(m.local_rot[-1], library_pose("idle"))
    assert np.allclose(m.root_pos[-1][[0, 2]], [1, 2], atol=1e-3)
    assert tc.post("/v1/motionbricks/jobs", json={"mode": "keys"}).status_code == 400
    assert tc.post("/v1/motionbricks/jobs", json={"mode": "keys", "keys": KEYS, "segment_tokens": [4, 20]}).status_code == 400
    assert tc.post("/v1/motionbricks/jobs", json={"mode": "locomotion"}).status_code == 400
    assert tc.post("/v1/motionbricks/jobs", json={"mode": "keys", "keys": [{"pose": {"x": 1}, "at": [0, 0]}]}).status_code == 400
    bad = run_job(tc, {"mode": "keys", "keys": [{"pose": {"library": "nope"}, "at": [0, 0]}]})
    assert bad["status"] == "failed" and bad["error"]["code"] == "library_entry_not_found"


def test_library_list_and_save(tc):
    names = {e["name"]: e for e in tc.get("/v1/motionbricks/library").json()["entries"]}
    assert {"idle", "tpose", "crouch", "arms_up", "squat"} <= set(names)
    assert names["idle"]["kind"] == "pose" and names["squat"]["kind"] == "primitive"
    first = run_job(tc, {"mode": "keys", "keys": KEYS})
    r = tc.post("/v1/motionbricks/library", json={"name": "my_crouch", "source": first["uris"]["motion.npz"],
                                                  "frame": int(motion_of(tc, first).segments[1][1]) - 1, "style": "mine"})
    assert r.status_code == 200, r.text
    assert r.json()["saved"]["kind"] == "pose" and r.json()["saved"]["style"] == "mine"
    r = tc.post("/v1/motionbricks/library", json={"name": "whole", "source": first["uris"]["motion.npz"]})
    assert r.json()["saved"]["kind"] == "clip"
    keys_uri = "data:application/json;base64," + base64.b64encode(json.dumps(
        {"format": "core-posekeys", "version": 1, "keys": KEYS[1:]}).encode()).decode()
    assert tc.post("/v1/motionbricks/library", json={"name": "my_seq", "source": keys_uri}).json()["saved"]["kind"] == "primitive"
    assert tc.post("/v1/motionbricks/library", json={"name": "idle", "source": keys_uri}).status_code == 400
    listed = {e["name"] for e in tc.get("/v1/motionbricks/library?kind=pose").json()["entries"]}
    assert "my_crouch" in listed and "whole" not in listed
    job = run_job(tc, {"mode": "keys", "keys": [{"pose": {"library": "idle"}, "at": [0, 0]},
                                                {"pose": {"library": "my_crouch"}, "at": [1, 1]},
                                                {"pose": {"library": "whole", "frame": 10}, "at": [2, 1]}]})
    assert job["status"] == "done", job
    assert same_body(motion_of(tc, job).local_rot[motion_of(tc, job).segments[1][1] - 1], library_pose("crouch"), 1e-2)
    assert run_job(tc, {"mode": "primitive", "primitives": [{"name": "my_seq", "at": [0, 0]}]})["status"] == "done"
    preview = tc.get(f"/v1/motionbricks/preview/{job['id']}").json()
    raw = np.frombuffer(base64.b64decode(preview["data"]), dtype="<f4").reshape(preview["frames"], 127)
    assert np.allclose(raw[:, :3], motion_of(tc, job).root_pos)


def test_samples_are_evaluation_only(tmp_path):
    """Bundled sample clips appear only with allow_samples, and jobs that use them say so."""
    from chs_server.motion.formats import motion_to_bvh, soma_motion
    from chs_server.motionbricks.library import builtin_poses

    repo = tmp_path / "motionbricks"
    clips = repo / "assets" / "motions" / "soma" / "locomotion"
    clips.mkdir(parents=True)
    rot, root = builtin_poses()["idle"]
    frames = 40
    local = np.repeat(rot[None], frames, 0).astype(np.float32)
    roots = np.repeat(root[None], frames, 0) + np.linspace(0, 1, frames)[:, None] * np.array([0, 0, 1.4])
    (clips / "Neutral_walk_forward_002__A057.bvh").write_text(motion_to_bvh(soma_motion(local, roots, 30.0), scale=100.0))
    prims = repo / "assets" / "smart_primitives" / "soma"
    prims.mkdir(parents=True)
    target = lambda i, t: {"id": i, "name": f"T{i}", "local_transform": {"translation": [0, 0, 0], "rotation_xyzw": [0, 0, 0, 1]},  # noqa: E731
                           "components": [{"type": "target_pose", "clip": "../../motions/soma/locomotion/Neutral_walk_forward_002__A057.bvh",
                                           "sample_time_seconds": t, "playback_mode": "time", "num_poses_to_use": 4,
                                           "transition_early_by_frames": 0, "min_tokens": 6, "max_tokens": 10, "ik_pin_mask": 0}],
                           "children": []}
    doc = {"format": "motionbricks.smart_primitive.authoring", "schema_version": 1, "name": "hop", "rig": "soma",
           "sequences": [{"id": 9, "name": "Hop", "node_ids": [2, 3], "pivot_node_id": 1}],
           "root": {"id": 1, "name": "Root", "local_transform": {"translation": [1, 0, 0], "rotation_xyzw": [0, 0, 0, 1]},
                    "components": [], "children": [target(2, 0.2), target(3, 1.0)]}}
    (prims / "hop.smart_primitive.json").write_text(json.dumps(doc))
    with make_client(CHS_MOTIONBRICKS_REPO_DIR=str(repo)) as tc:
        wait_ready(tc)
        names = {e["name"] for e in tc.get("/v1/motionbricks/library").json()["entries"]}
        assert "Neutral_walk_forward_002__A057" not in names and "hop" not in names
    with make_client(CHS_MOTIONBRICKS_REPO_DIR=str(repo), CHS_MOTIONBRICKS_ALLOW_SAMPLES="true") as tc:
        wait_ready(tc)
        entries = {e["name"]: e for e in tc.get("/v1/motionbricks/library").json()["entries"]}
        walk = entries["Neutral_walk_forward_002__A057"]
        assert walk["kind"] == "clip" and walk["gait"] == "walk" and walk["source"] == "sample" and walk["evaluation_only"]
        assert abs(walk["speed_mps"] - 1.05) < 0.1
        job = run_job(tc, {"mode": "keys", "keys": [{"pose": {"library": "idle"}, "at": [0, 0]},
                                                    {"pose": {"library": walk["name"], "frame": 5}, "at": [1, 0]}]})
        assert job["status"] == "done", job
        assert motion_of(tc, job).meta["evaluation_only"] is True and job["stats"]["evaluation_only"] is True
        hop = run_job(tc, {"mode": "primitive", "primitives": [{"name": "hop", "at": [0, 0]}]})
        assert hop["status"] == "done", hop
        m = motion_of(tc, hop)
        assert len(m.segments) == 2 and m.meta["evaluation_only"] is True
        # the Smart Primitive's root is 1 m along the runtime's +X (= the contract's +X): the clip's own
        # root at 1.0 s (z = 1.4 * 29/39 m) lands there too
        assert np.allclose(m.root_pos[-1][[0, 2]], [1.0, 1.4 * 30 / 39], atol=0.05)


# ---------------------------------------------------------------------------- live


def recv_frames(ws, n: int) -> list[np.ndarray]:
    rows = []
    while len(rows) < n:
        msg = ws.receive()
        if msg.get("bytes") is not None:
            data = msg["bytes"]
            assert len(data) == 127 * 4
            rows.append(np.frombuffer(data, dtype="<f4"))
    return rows


def recv_event(ws, event: str) -> dict:
    for _ in range(500):
        msg = ws.receive()
        if msg.get("text"):
            data = json.loads(msg["text"])
            if data.get("event") == event:
                return data
            assert data.get("event") != "error", data
    raise AssertionError(f"no {event} event")


def test_live_session_steers(tc):
    with tc.websocket_connect("/v1/motionbricks/ws") as ws:
        ws.send_json({"op": "open", "id": 1, "start": {"library": "idle"}, "at": [0, 0], "style": "freestyle"})
        opened = recv_event(ws, "opened")
        assert opened["floats_per_frame"] == 127 and opened["joints"] == list(formats.SOMA30_JOINTS)
        assert len(opened["rest_local_pos"]) == J
        still = recv_frames(ws, 10)
        assert np.allclose(still[-1][:3], still[0][:3], atol=1e-3)  # standing
        q = still[-1][3:123].reshape(J, 4)
        assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-3) and np.all(still[-1][123:] == 1)
        t0 = time.time()
        ws.send_json({"op": "steer", "id": 2, "speed": 2.0, "heading_deg": 90})
        recv_event(ws, "steering")
        moving = recv_frames(ws, 60)
        rate = 60 / (time.time() - t0)
        assert 15 < rate < 60  # about 30 Hz
        d = moving[-1][:3] - moving[0][:3]
        assert d[0] > 0.5 and abs(d[2]) < 0.4  # heading 90 = +X
        ws.send_json({"op": "key", "id": 3, "pose": {"library": "crouch"}, "at": [0, 0], "facing_deg": 180})
        key = recv_event(ws, "key")
        rows = recv_frames(ws, key["frames"] + 5)
        assert np.allclose(rows[-1][[0, 2]], [0, 0], atol=0.02)
        assert same_body(rows[-1][3:123].reshape(J, 4), library_pose("crouch"))
        ws.send_json({"op": "primitive", "id": 4, "name": "reach_up", "at": [0, 0]})
        assert recv_event(ws, "primitive")["keys"] == 2
        ws.send_json({"op": "status", "id": 5})
        assert recv_event(ws, "status")["frames_sent"] > 70
        ws.send_json({"op": "close", "id": 6})
        recv_event(ws, "closed")
    assert tc.get("/v1/motionbricks/status").json()["live"]["sessions"] == 0


def test_live_session_limit():
    with make_client(CHS_MOTIONBRICKS_MAX_LIVE_SESSIONS="1") as tc:
        wait_ready(tc)
        with tc.websocket_connect("/v1/motionbricks/ws") as a, tc.websocket_connect("/v1/motionbricks/ws") as b:
            a.send_json({"op": "open", "id": 1})
            recv_event(a, "opened")
            b.send_json({"op": "open", "id": 1})
            err = json.loads(b.receive()["text"])
            assert err["event"] == "error" and err["error"]["code"] == "queue_full"


# ---------------------------------------------------------------------------- recycling


def test_worker_recycles_after_exit_75(tc):
    import asyncio

    engine = tc.app.state.motionbricks
    pid = engine.worker.pid
    tc.portal.call(lambda: engine.call("/recycle", {"reason": "test"}))
    deadline = time.time() + 20
    while time.time() < deadline and not (engine.recycles == 1 and engine.state == "ready" and engine.worker.pid != pid):
        time.sleep(0.05)
    assert engine.recycles == 1 and engine.state == "ready" and engine.worker.pid != pid
    assert engine.restarts == 0  # a planned restart, not a crash
    assert run_job(tc, {"mode": "keys", "keys": KEYS})["status"] == "done"
    # a worker that leaves in the middle of a call: the caller gets worker_recycled (Flows retries those)
    from chs_server.errors import ChsError

    body = {"mode": "keys", "mock_recycle": True, "joint_names": list(formats.SOMA30_JOINTS),
            "parents": list(formats.SOMA30_PARENTS), "out_path": str(Path(tempfile.mkdtemp()) / "x.npz")}
    with pytest.raises(ChsError) as err:
        tc.portal.call(lambda: engine.call("/generate", body, timeout=20))
    assert err.value.code == "worker_recycled"
    deadline = time.time() + 20
    while time.time() < deadline and not (engine.recycles == 2 and engine.state == "ready"):
        time.sleep(0.05)
    assert engine.recycles == 2 and engine.state == "ready"
    _ = asyncio


# ---------------------------------------------------------------------------- pure parts


def test_bvh_round_trip_and_tags():
    from chs_server.motionbricks import library, synth

    rng = np.random.default_rng(1)
    rot = synth.qnorm(np.tile([0, 0, 0, 1.0], (12, J, 1)) + rng.normal(0, 0.2, (12, J, 4)))
    root = rng.normal(0, 1, (12, 3)) + [0, 1, 0]
    path = Path(tempfile.mkdtemp()) / "x.bvh"
    path.write_text(formats.motion_to_bvh(formats.soma_motion(rot.astype(np.float32), root, 30.0), scale=100.0))
    clip = library.bvh_to_soma30(library.read_bvh(path))
    assert np.allclose(np.abs(np.sum(clip["local_rot"] * rot, axis=-1)), 1, atol=1e-4)
    assert np.allclose(clip["root_pos"], root, atol=1e-4) and clip["fps"] == 30
    assert library.tags_from_name("jog_ff_loop_270_R_very_fast_002__A455")["speed"] == "very_fast"
    assert library.tags_from_name("crouch_idle_001__A529")["gait"] == "idle"


def test_adapter_space_conversion_round_trip():
    """The real adapter's numpy conversions, on a made-up runtime skeleton with extra joints (fingers)."""
    from chs_server.motionbricks import synth
    from chs_server.motionbricks.worker import MotionBricksAdapter

    rest_pos, _ = formats.default_soma_rest()
    names = list(formats.SOMA30_JOINTS)
    parents = list(formats.SOMA30_PARENTS)
    # add a finger chain between LeftHand and LeftHandMiddleEnd, and a twist joint under LeftForeArm
    full_names, full_parents, full_pos = [], [], []
    for j, n in enumerate(names):
        if n == "LeftHandMiddleEnd":
            full_names += ["LeftHandMiddle1"]
            full_parents += [full_names.index("LeftHand")]
            full_pos += [rest_pos[j] * 0.5]
            full_names += [n]
            full_parents += [len(full_names) - 2]
            full_pos += [rest_pos[j] * 0.5]
            continue
        full_names.append(n)
        full_parents.append(-1 if parents[j] < 0 else full_names.index(names[parents[j]]))
        full_pos.append(rest_pos[j])
    full_names.append("LeftForeArmTwist")
    full_parents.append(full_names.index("LeftForeArm"))
    full_pos.append([0.1, 0, 0])
    ad = MotionBricksAdapter("", "fp16", "")
    ad.names, ad.parents = full_names, full_parents
    ad.ref_pos = np.asarray(full_pos, dtype=np.float64)
    ad.ref_rot = synth.qnorm(np.tile([0, 0, 0, 1.0], (len(full_names), 1)) + 0.05)
    ad.m_pos, ad.m_rot = np.zeros(3), synth.qaxis((1, 0, 0), np.pi / 2)
    ad.prepare_reference()
    # the contract's rest pose (identity rotations) is the runtime's own bind pose
    ident = np.tile([0, 0, 0, 1.0], (1, J, 1))
    bind = ad.to_runtime(ident, [[0, 0.95, 0]], names, parents)[0]
    assert np.allclose(np.abs(np.sum(bind[1:, 3:] * ad.ref_rot[1:], axis=-1)), 1, atol=1e-5)
    assert np.allclose(np.abs(np.sum(bind[0, 3:] * synth.qmul(ad.m_rot, ad.ref_rot[0]), axis=-1)), 1, atol=1e-5)
    rng = np.random.default_rng(3)
    rot = synth.qnorm(np.tile([0, 0, 0, 1.0], (5, J, 1)) + rng.normal(0, 0.3, (5, J, 4)))
    root = rng.normal(0, 1, (5, 3))
    rt = ad.to_runtime(rot, root, names, parents)
    assert rt.shape == (5, len(full_names), 7)
    # the root goes to the Z-up world: model +Y up becomes world +Z
    assert np.allclose(rt[:, 0, :3], synth.qrot(ad.m_rot, root), atol=1e-5)
    back_rot, back_root = ad.from_runtime(rt, names, parents)
    assert np.allclose(back_root, root, atol=1e-5)
    assert np.allclose(np.abs(np.sum(back_rot * rot, axis=-1)), 1, atol=1e-4)
    rp, rr = ad.rest(names, parents)
    assert rp.shape == (J, 3) and rr.shape == (J, 4)
    # the SOMA30 rest pose (identity rotations) puts every joint where the runtime's reference pose has it
    assert np.allclose(rr, [0, 0, 0, 1])
    ref_pos = ad.ref_pos.copy()
    ref_pos[0] = [0, ref_pos[0][1], 0]
    full_w, _ = synth.fk(full_parents, ref_pos, ad.ref_rot)
    soma_w, _ = synth.fk(parents, rp, rr)
    idx = [full_names.index(n) for n in names]
    rel_full = full_w[idx] - full_w[0]
    rel_soma = soma_w - soma_w[0]
    assert np.allclose(rel_full, rel_soma, atol=1e-5)


def test_worker_imports_the_runtime_not_itself(tmp_path):
    """chs_server/motionbricks shares its name with NVIDIA's package: the worker must not shadow it."""
    import subprocess
    import sys

    from chs_server.motionbricks import worker

    fake = tmp_path / "checkout" / "motionbricks"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("WHO = 'nvidia'\n")
    code = ("import runpy, sys; sys.argv = ['worker.py']; "
            f"g = runpy.run_path({str(worker.__file__)!r}, run_name='not_main'); "
            f"sys.path.insert(0, {str(tmp_path / 'checkout')!r}); import motionbricks; print(motionbricks.WHO); "
            "print(g['_synth']().FPS)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(Path(worker.__file__).parent),
                         env={**os.environ, "PYTHONPATH": str(Path(worker.__file__).parents[2])})
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["nvidia", "30"]


def test_adapter_reads_a_z_up_root_reference():
    """VERIFY guard: a USD skeleton whose root reference carries the Z-up turn gives a Y-up rest pose."""
    from chs_server.motionbricks import synth
    from chs_server.motionbricks.worker import MotionBricksAdapter

    rest_pos, _ = formats.default_soma_rest()
    m_rot = synth.qaxis((1, 0, 0), np.pi / 2)
    ad = MotionBricksAdapter("", "fp16", "")
    ad.names, ad.parents = list(formats.SOMA30_JOINTS), list(formats.SOMA30_PARENTS)
    ad.ref_pos = np.asarray(rest_pos, dtype=np.float64).copy()
    ad.ref_pos[0] = synth.qrot(m_rot, rest_pos[0])  # (0, 0, 0.95): authored Z up
    ad.ref_rot = np.tile([0, 0, 0, 1.0], (J, 1))
    ad.ref_rot[0] = m_rot
    ad.m_pos, ad.m_rot = np.zeros(3), m_rot
    ad.prepare_reference()
    rp, rr = ad.rest(ad.names, ad.parents)
    assert np.allclose(rp, rest_pos, atol=1e-5) and np.allclose(rr, [0, 0, 0, 1])
    rt = ad.to_runtime(np.tile([0, 0, 0, 1.0], (1, J, 1)), [[0, 0.95, 0]], ad.names, ad.parents)
    back, root = ad.from_runtime(rt, ad.names, ad.parents)
    assert np.allclose(np.abs(back[..., 3]), 1, atol=1e-5) and np.allclose(root, [[0, 0.95, 0]], atol=1e-5)


def test_identity_rest_conversion():
    from chs_server.motionbricks import synth

    rng = np.random.default_rng(5)
    rest = synth.qnorm(np.tile([0, 0, 0, 1.0], (J, 1)) + rng.normal(0, 0.2, (J, 4)))
    rot = synth.qnorm(np.tile([0, 0, 0, 1.0], (3, J, 1)) + rng.normal(0, 0.2, (3, J, 4)))
    # the rest pose itself becomes identity; identity-rest input is left alone
    assert np.allclose(np.abs(synth.identity_rest(rest[None], rest, formats.SOMA30_PARENTS)[..., 3]), 1, atol=1e-6)
    assert np.array_equal(synth.identity_rest(rot, np.tile([0, 0, 0, 1.0], (J, 1)), formats.SOMA30_PARENTS), rot)
    # and world rotations change by exactly the rest's: D = W * W_rest^-1
    out = synth.identity_rest(rot, rest, formats.SOMA30_PARENTS)
    _, w = synth.fk(formats.SOMA30_PARENTS, np.zeros((J, 3)), rot)
    _, wr = synth.fk(formats.SOMA30_PARENTS, np.zeros((J, 3)), rest)
    _, d = synth.fk(formats.SOMA30_PARENTS, np.zeros((J, 3)), out)
    assert np.allclose(np.abs(np.sum(d * synth.qmul(w, synth.qconj(wr)), axis=-1)), 1, atol=1e-5)


def test_keys_closer_than_a_generation_land_late_then_catch_up(tc):
    keys = [{"pose": {"library": "idle"}, "at": [0, 0], "t": 0.0},
            {"pose": {"library": "crouch"}, "at": [0.3, 0], "t": 0.5},   # 15 frames: can't, lands on 24
            {"pose": {"library": "idle"}, "at": [0.6, 0], "t": 1.0},     # 30: lands on 48
            {"pose": {"library": "arms_up"}, "at": [1.0, 0], "t": 2.5}]  # 75: the time is made up
    job = run_job(tc, {"mode": "keys", "keys": keys})
    m = motion_of(tc, job)
    assert m.meta["key_frames"] == [0, 24, 48, 75]
    plan = tc.get(job["urls"]["plan.json"]).json()
    assert [k["late_s"] for k in plan["keys"]] == [0.0, 0.3, 0.6, 0.0]
    assert plan["late_s"] == 0.6 and job["stats"]["late_s"] == 0.6


def test_kimodo_style_keys_fall_back_to_inline(tc):
    """Kimodo's keys.json: pose = {motion: core://kimodo/..., t} plus a key-level inline copy of the frame."""
    inline = formats.encode_inline_pose(library_pose("crouch"))
    keys = {"format": "core-posekeys", "version": 1, "skeleton": "soma30",
            "keys": [{"pose": {"library": "idle"}, "at": [0, 0], "facing_deg": 0, "t": 0.0},
                     {"pose": {"motion": "core://kimodo/jobs/gone0000000/motion.npz", "t": 1.0}, "inline": inline,
                      "at": [1, 0.5], "facing_deg": 30, "t": 1.5}]}
    job = run_job(tc, {"mode": "keys", "keys": keys})
    assert job["status"] == "done", job
    m = motion_of(tc, job)
    assert same_body(m.local_rot[-1], library_pose("crouch")) and np.allclose(m.root_pos[-1][[0, 2]], [1, 0.5], atol=1e-3)
    plan = tc.get(job["urls"]["plan.json"]).json()
    assert len(plan["fallbacks"]) == 1 and plan["fallbacks"][0]["motion"].startswith("core://kimodo/")
    assert job["stats"]["inline_fallbacks"] == 1
    # without the inline copy the job fails and says why
    keys["keys"][1].pop("inline")
    bad = run_job(tc, {"mode": "keys", "keys": keys})
    assert bad["status"] == "failed" and bad["error"]["code"] in ("invalid_request", "service_stopped", "job_not_found")


def test_worker_crash_mid_job_is_retryable():
    import signal

    with make_client(CHS_MOTIONBRICKS_MOCK_DELAY_S="2") as tc:
        wait_ready(tc, 30)
        engine = tc.app.state.motionbricks
        r = tc.post("/v1/motionbricks/jobs", json={"mode": "keys", "keys": KEYS})
        job_id = r.json()["id"]
        deadline = time.time() + 10
        while tc.get(f"/v1/motionbricks/jobs/{job_id}").json()["stage"] != "generate" and time.time() < deadline:
            time.sleep(0.02)
        time.sleep(0.3)
        queued = tc.post("/v1/motionbricks/jobs", json={"mode": "keys", "keys": KEYS}).json()["id"]
        os.kill(engine.worker.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        deadline = time.time() + 30
        while time.time() < deadline and tc.get(f"/v1/motionbricks/jobs/{job_id}").json()["status"] == "running":
            time.sleep(0.05)
        failed = tc.get(f"/v1/motionbricks/jobs/{job_id}").json()
        assert failed["status"] == "failed" and failed["error"]["code"] == "worker_recycled", failed
        # the queued job waited for the restarted worker instead of failing with engine_error
        deadline = time.time() + 40
        while time.time() < deadline and tc.get(f"/v1/motionbricks/jobs/{queued}").json()["status"] in ("queued", "running"):
            time.sleep(0.1)
        assert tc.get(f"/v1/motionbricks/jobs/{queued}").json()["status"] == "done"
        assert engine.restarts == 0  # reset by the job that went through
        assert run_job(tc, {"mode": "keys", "keys": KEYS}, timeout=40)["status"] == "done"


def test_live_session_reopens_after_recycle(tc):
    engine = tc.app.state.motionbricks
    with tc.websocket_connect("/v1/motionbricks/ws") as ws:
        ws.send_json({"op": "open", "id": 1, "at": [1, 2]})
        recv_event(ws, "opened")
        before = recv_frames(ws, 10)[-1]
        tc.portal.call(lambda: engine.call("/recycle", {"reason": "test"}))
        deadline = time.time() + 20
        while time.time() < deadline and not (engine.recycles == 1 and engine.state == "ready"):
            time.sleep(0.05)
        assert engine.recycles == 1
        rows = []
        while len(rows) < 30:  # frames keep coming from the new worker
            msg = ws.receive()
            if msg.get("bytes") is not None:
                rows.append(np.frombuffer(msg["bytes"], dtype="<f4"))
        assert np.allclose(rows[-1][:3], before[:3], atol=0.05)  # it went on from where it stood
        ws.send_json({"op": "steer", "id": 2, "speed": 1.5, "heading_deg": 0})
        recv_event(ws, "steering")
        moving = recv_frames(ws, 45)
        assert moving[-1][2] - moving[0][2] > 0.3


def test_idle_unload_and_restart():
    with make_client(CHS_MOTIONBRICKS_IDLE_UNLOAD_S="0.5") as tc:
        wait_ready(tc)
        engine = tc.app.state.motionbricks
        deadline = time.time() + 15
        while time.time() < deadline and not engine.unloaded:
            time.sleep(0.05)
        assert engine.unloaded and engine.worker is None
        assert "unloaded" in tc.get("/v1/services/motionbricks").json()["summary"]
        job = run_job(tc, {"mode": "keys", "keys": KEYS}, timeout=30)  # the job starts it again
        assert job["status"] == "done" and job["timings"]["load_ms"] > 0
        assert engine.unloads >= 1 and engine.worker_generation >= 2
        with tc.websocket_connect("/v1/motionbricks/ws") as ws:  # a live session keeps it up
            ws.send_json({"op": "open", "id": 1})
            recv_event(ws, "opened")
            recv_frames(ws, 45)
            assert not engine.unloaded


def test_continuing_from_a_motion_with_other_rest_rotations(tc):
    """A start motion whose rest rotations aren't identity is handed over by world-space change from rest."""
    from chs_server.motionbricks import synth

    first = run_job(tc, {"mode": "keys", "keys": KEYS})
    m1 = motion_of(tc, first)
    rng = np.random.default_rng(2)
    rest = synth.qnorm(np.tile([0, 0, 0, 1.0], (J, 1)) + rng.normal(0, 0.15, (J, 4)))
    # the same world pose on a skeleton bound with rotations ``rest``: W' = W * rest_world
    _, w = synth.fk(formats.SOMA30_PARENTS, np.zeros((J, 3)), m1.local_rot)
    _, wr = synth.fk(formats.SOMA30_PARENTS, np.zeros((J, 3)), rest)
    w2 = synth.qmul(w, wr)
    local = np.zeros_like(w2)
    for j, p in enumerate(formats.SOMA30_PARENTS):
        local[:, j] = w2[:, j] if p < 0 else synth.qmul(synth.qconj(w2[:, p]), w2[:, j])
    other = formats.Motion(fps=30, joint_names=list(formats.SOMA30_JOINTS), parents=list(formats.SOMA30_PARENTS),
                           rest_local_pos=m1.rest_local_pos, rest_local_rot=rest.astype(np.float32),
                           local_rot=synth.qnorm(local).astype(np.float32), root_pos=m1.root_pos)
    buf = io.BytesIO()
    formats.save_motion(buf, other)
    uri = "data:application/octet-stream;base64," + base64.b64encode(buf.getvalue()).decode()
    job = run_job(tc, {"mode": "keys", "keys": [{"pose": {"library": "idle"}, "at": [4, 4]}], "start": uri})
    assert job["status"] == "done", job
    m2 = motion_of(tc, job)
    # the first new frame continues the old last pose (identity-rest), not a garbled one
    d = np.abs(np.sum(m2.local_rot[0][1:] * m1.local_rot[-1][1:], axis=-1))
    assert d.min() > 0.98
