"""The Kimodo service with its worker in mock mode (no Kimodo, GPU or download), and the conversion from
Kimodo's 77-joint SOMA output to core-motion / core-posekeys.

The worker really is started as a separate process and spoken to over HTTP, exactly as with Kimodo; only
its insides are fake (a keyword-driven generator that writes Kimodo-shaped 77-joint output).
"""

from __future__ import annotations

import io
import os
import tempfile
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chs_server.kimodo import mock
from chs_server.kimodo.convert import ConvertError, estimate_contacts, extract_keys, facing_deg, kimodo_to_motion
from chs_server.kimodo.engine import build_timeline, segment_frames
from chs_server.motion import formats as F

LOCAL = ("127.0.0.1", 50000)


@pytest.fixture(autouse=True)
def _restore_env():
    """make_client() sets CHS_* variables; put them back so later test files see their own defaults."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def make_client(**env: str) -> TestClient:
    os.environ.update({
        "CHS_MOCK": "true", "CHS_API_KEY": "", "CHS_ADMIN_KEY": "", "CHS_AMARAN_ENABLED": "false",
        "CHS_HA_ENABLED": "false", "CHS_STORE_ENABLED": "false", "CHS_CLEF_ENABLED": "false",
        "CHS_TRACK_ENABLED": "false", "CHS_IMAGE_ENABLED": "false", "CHS_MESH_ENABLED": "false",
        "CHS_RIG_ENABLED": "false", "CHS_KIMODO_ENABLED": "true", "CHS_KIMODO_MOCK_DELAY_S": "0.1",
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
        s = tc.get("/v1/services/kimodo").json()
        if s["state"] == "running" and s["health"] == "ok" and s["summary"].startswith("ready"):
            return s
        time.sleep(0.05)
    raise AssertionError(f"kimodo never became ready: {s}")


@pytest.fixture
def tc():
    with make_client() as client:
        wait_ready(client)
        yield client


def wait_job(tc: TestClient, job_id: str, timeout: float = 30) -> dict:
    deadline = time.time() + timeout
    job = {}
    while time.time() < deadline:
        job = tc.get(f"/v1/kimodo/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} didn't finish: {job}")


def run_job(tc: TestClient, **params) -> dict:
    r = tc.post("/v1/kimodo/jobs", json=params)
    assert r.status_code == 202, r.text
    job = wait_job(tc, r.json()["id"])
    assert job["status"] == "done", job
    return job


def fetch_motion(tc: TestClient, job: dict, name: str = "motion.npz") -> F.Motion:
    r = tc.get(job["urls"][name])
    assert r.status_code == 200
    return F.load_motion(r.content)


# ---------------------------------------------------------------------------- the service


def test_service_listed_and_page(tc):
    info = tc.get("/v1/services/kimodo").json()
    assert info["ui"] == "/ui/kimodo" and info["details"]["mock"] is True
    assert info["details"]["model_state"] == "loaded"
    assert any(s["id"] == "kimodo" for s in tc.get("/v1/services").json()["services"])
    page = tc.get("/ui/kimodo")
    assert page.status_code == 200 and "Kimodo" in page.text and "/v1/kimodo" in page.text


def test_schema(tc):
    s = tc.get("/v1/kimodo/schema").json()
    assert s["service"] == "kimodo" and s["main_file"] == "motion.npz"
    assert s["stages"] == ["encode", "sample", "export"]
    assert s["outputs"]["motion.npz"] == "core-motion" and s["outputs"]["keys.json"] == "core-posekeys"
    assert "prompts" in s["request"]["properties"] and "num_samples" in s["request"]["properties"]


def test_single_prompt(tc):
    job = run_job(tc, prompts="A person walks forward.", duration_s=3.0, seed=1)
    m = fetch_motion(tc, job)
    F.validate_motion(m)
    assert m.fps == 30.0 and m.num_frames == 90
    assert m.joint_names == list(F.SOMA30_JOINTS) and list(m.parents) == list(F.SOMA30_PARENTS)
    assert m.meta["source"] == "kimodo" and m.meta["seed"] == 1
    assert m.root_pos[-1, 2] - m.root_pos[0, 2] > 1.5  # walked forward (+Z)
    assert 0 < m.foot_contacts.mean() < 1  # a gait: feet both planted and lifted
    assert job["stats"]["frames"] == 90 and job["uris"]["motion.npz"] == f"core://kimodo/jobs/{job['id']}/motion.npz"
    assert set(job["files"]) == {"motion.npz", "keys.json"}  # mock: no kimodo.npz, no BVH unless asked
    assert m.rest_local_pos[0, 1] > 0.5  # the hips stand above the floor in the rest pose


def test_timeline_and_bvh(tc):
    job = run_job(tc, prompts=[{"text": "walk forward", "duration": 2.0}, {"text": "sit down", "duration": 1.5},
                               {"text": "wave hello"}], duration_s=5.0, seed=3, bvh=True)
    m = fetch_motion(tc, job)
    assert m.num_frames == 150
    assert m.segments.tolist() == [[0, 60], [60, 105], [105, 150]]
    assert [s["text"] for s in m.meta["prompts"]] == ["walk forward", "sit down", "wave hello"]
    # sitting lowers the hips, compared with walking
    assert m.root_pos[95, 1] < m.root_pos[30, 1] - 0.2
    bvh = tc.get(job["urls"]["motion.bvh"]).text
    assert bvh.startswith("HIERARCHY") and "ROOT Hips" in bvh and "Frames: 150" in bvh


def test_samples_and_seed(tc):
    job = run_job(tc, prompts="a person jogs in a circle", duration_s=2.0, num_samples=3, seed=11)
    assert {"motion.npz", "motion_1.npz", "motion_2.npz"} <= set(job["files"])
    a, b, c = (fetch_motion(tc, job, n) for n in ("motion.npz", "motion_1.npz", "motion_2.npz"))
    assert not np.allclose(a.local_rot, b.local_rot) and not np.allclose(b.local_rot, c.local_rot)
    assert b.meta["sample"] == 1
    again = run_job(tc, prompts="a person jogs in a circle", duration_s=2.0, num_samples=1, seed=11)
    a2 = fetch_motion(tc, again)
    assert np.array_equal(a.local_rot, a2.local_rot) and np.array_equal(a.root_pos, a2.root_pos)
    other = fetch_motion(tc, run_job(tc, prompts="a person jogs in a circle", duration_s=2.0, seed=12))
    assert not np.allclose(a.local_rot, other.local_rot)


def test_keys_match_motion(tc):
    job = run_job(tc, prompts="a person walks forward then stops", duration_s=4.0, seed=5, extract_keys=[0.0, 1.0, 2.5])
    m = fetch_motion(tc, job)
    pk = F.load_posekeys(tc.get(job["urls"]["keys.json"]).content)
    assert [k.t for k in pk.keys] == [0.0, 1.0, 2.5]
    for k in pk.keys:
        f = int(round(k.t * 30))
        assert k.pose == {"motion": job["uris"]["motion.npz"], "t": k.t}
        assert np.array_equal(F.decode_inline_pose(k.extra["inline"]), m.local_rot[f])
        assert k.at == pytest.approx((m.root_pos[f, 0], m.root_pos[f, 2]), abs=1e-3)
    auto = run_job(tc, prompts="a person squats", duration_s=3.0, seed=2, max_keys=3)
    pk = F.load_posekeys(tc.get(auto["urls"]["keys.json"]).content)
    assert 1 <= len(pk.keys) <= 3 and auto["stats"]["keys"] == len(pk.keys)
    none = run_job(tc, prompts="idle", duration_s=1.0, extract_keys=None)
    assert "keys.json" not in none["files"]


def test_generate_and_bad_requests(tc):
    r = tc.post("/v1/kimodo/generate", json={"prompts": "a person jumps", "duration_s": 1.5, "seed": 4})
    assert r.status_code == 200 and r.headers["x-core-uri"].endswith("/motion.npz")
    assert F.load_motion(r.content).num_frames == 45
    for bad in ({"prompts": ""}, {"prompts": "x", "num_samples": 9}, {"prompts": "x", "duration_s": 999},
                {"prompts": [{"text": "a", "duration": 2}, "b"], "duration_s": 1},
                {"prompts": "x", "duration_s": 1, "constraints": [{"type": "teleport"}]},
                {"prompts": "x", "duration_s": 1, "constraints": [{"type": "root2d", "frame_indices": [500]}]},
                {"prompts": "x", "duration_s": 1, "extract_keys": [3.0]}, {"prompts": "x", "bogus": 1}):
        r = tc.post("/v1/kimodo/jobs", json=bad)
        assert r.status_code == 400, (bad, r.text)
    ok = run_job(tc, prompts="walk", duration_s=1.0, constraints=[{"type": "root2d", "frame_indices": [0, 29],
                                                                   "smooth_root_2d": [[0, 0], [0, 1]]}])
    assert "ignores constraints" in ok["stats"]["note"]


def test_cancel(tc):
    with make_client(CHS_KIMODO_MOCK_DELAY_S="3") as slow:
        wait_ready(slow, timeout=30)
        job = slow.post("/v1/kimodo/jobs", json={"prompts": "walk", "duration_s": 1.0}).json()
        deadline = time.time() + 10
        while slow.get(f"/v1/kimodo/jobs/{job['id']}").json()["status"] != "running" and time.time() < deadline:
            time.sleep(0.05)
        slow.post(f"/v1/kimodo/jobs/{job['id']}/cancel")
        assert wait_job(slow, job["id"])["status"] == "cancelled"


def test_worker_lost_mid_job_is_retryable():
    import signal

    with make_client(CHS_KIMODO_MOCK_DELAY_S="2") as tc:
        wait_ready(tc, timeout=30)
        job = tc.post("/v1/kimodo/jobs", json={"prompts": "walk", "duration_s": 1.0}).json()
        deadline = time.time() + 10
        while tc.get(f"/v1/kimodo/jobs/{job['id']}").json()["stage"] != "sample" and time.time() < deadline:
            time.sleep(0.05)
        os.kill(tc.get("/v1/kimodo/status").json()["worker"]["pid"], getattr(signal, "SIGKILL", signal.SIGTERM))
        failed = wait_job(tc, job["id"])
        assert failed["status"] == "failed" and failed["error"]["code"] == "worker_recycled", failed
        assert run_job(tc, prompts="walk", duration_s=1.0)["status"] == "done"  # a fresh worker


def test_without_kimodo_installed_says_how_to_fix_it():
    import sys

    # The real adapter in CORE's own Python, which has no Kimodo: the service explains instead of crashing.
    with make_client(CHS_KIMODO_MOCK="false", CHS_KIMODO_PYTHON=sys.executable) as tc:
        deadline = time.time() + 20
        s = {}
        while time.time() < deadline:
            s = tc.get("/v1/services/kimodo").json()
            if s["health"] == "error":
                break
            time.sleep(0.05)
        assert s["health"] == "error" and "setup-kimodo.cmd" in s["summary"], s
        assert tc.post("/v1/kimodo/jobs", json={"prompts": "walk"}).status_code == 503


@pytest.mark.parametrize("failure", ["cuda_error", "out_of_memory"])
def test_gpu_failure_is_retryable(tc, failure):
    """The worker answers a CUDA error / out of GPU memory, then leaves for a fresh process: the job fails with
    worker_recycled (Flows retries those), and the next job runs on a new worker."""
    pid = tc.get("/v1/kimodo/status").json()["worker"]["pid"]
    r = tc.post("/v1/kimodo/jobs", json={"prompts": f"walk __{failure}__", "duration_s": 1.0})
    job = wait_job(tc, r.json()["id"])
    assert job["status"] == "failed" and job["error"]["code"] == "worker_recycled", job
    deadline = time.time() + 10
    while tc.get("/v1/kimodo/status").json()["worker"]["alive"] and time.time() < deadline:
        time.sleep(0.05)
    again = run_job(tc, prompts="walk", duration_s=1.0)
    st = tc.get("/v1/kimodo/status").json()
    assert st["worker"]["pid"] != pid and st["worker"]["fresh_starts_after_gpu_errors"] == 1
    assert again["status"] == "done"


FAKE = os.path.join(os.path.dirname(__file__), "fake_kimodo")


def test_real_adapter_with_stand_in_kimodo(tmp_path):
    """The worker's real Kimodo code path (encoder from Kimodo's preset, load_model, the batched call, slicing the
    samples, saving Kimodo's own npz) with stand-in torch and kimodo packages from tests/fake_kimodo."""
    import json
    import sys

    log = tmp_path / "kimodo.json"
    os.environ["PYTHONPATH"] = os.pathsep.join([FAKE, os.environ.get("PYTHONPATH", "")])
    os.environ["FAKE_KIMODO_LOG"] = str(log)
    with make_client(CHS_KIMODO_MOCK="false", CHS_KIMODO_PYTHON=sys.executable, CHS_KIMODO_DETERMINISTIC="true",
                     CHS_KIMODO_REPO_DIR=str(tmp_path / "no-checkout")) as tc:
        d = wait_ready(tc)["details"]
        assert d["mock"] is False and d["worker"]["versions"]["torch"] == "0.0-fake"
        job = run_job(tc, prompts=[{"text": "walk forward", "duration": 1.0}, {"text": "sit down", "duration": 1.0}],
                      num_samples=2, seed=9, constraints=[{"type": "root2d", "frame_indices": [0]}])
        assert {"motion.npz", "motion_1.npz", "kimodo.npz", "kimodo_1.npz", "keys.json"} <= set(job["files"])
        a, b = fetch_motion(tc, job), fetch_motion(tc, job, "motion_1.npz")
        assert a.num_frames == b.num_frames == 60 and not np.allclose(a.local_rot, b.local_rot)
        assert a.meta["mock"] is False and a.meta["foot_contacts"] == "estimated"  # Kimodo gave 6 channels
        assert job["stats"]["post_processing"] is False and "MotionCorrection" in job["stats"]["note"]
        with np.load(io.BytesIO(tc.get(job["urls"]["kimodo.npz"]).content)) as z:
            assert z["posed_joints"].shape == (60, 77, 3)
        calls = json.loads(log.read_text())
        load = next(c for c in calls if c["event"] == "load_model")
        assert load["text_encoder"] == "LLM2VecEncoder" and load["env_mode"] == "local"
        call = next(c for c in calls if c["event"] == "call")
        assert call["encoder_device"] == "cpu" and call["multi_prompt"] is True and call["num_samples"] == 2
        assert call["texts"] == ["walk forward", "sit down"] and call["frames"] == [30, 30]
        assert call["constraints"] == 1 and call["seed"] == 9 and call["deterministic"] is True
        assert call["return_numpy"] is True and call["post_processing"] is False
        single = run_job(tc, prompts="wave", duration_s=1.0)
        assert fetch_motion(tc, single).num_frames == 30


def test_keys_hand_off_to_motionbricks():
    """keys.json from a Kimodo job drives a MotionBricks keys job (both mock): the key poses land on the frames
    MotionBricks reports as hit, and the inline copies equal the poses there."""
    pytest.importorskip("chs_server.motionbricks.service")
    with make_client(CHS_MOTIONBRICKS_ENABLED="true") as tc:
        wait_ready(tc)
        deadline = time.time() + 20
        while tc.get("/v1/services/motionbricks").json()["health"] != "ok" and time.time() < deadline:
            time.sleep(0.05)
        k = run_job(tc, prompts=[{"text": "walk forward", "duration": 3}, {"text": "sit down", "duration": 2}], seed=1)
        pk = F.load_posekeys(tc.get(k["urls"]["keys.json"]).content)
        gaps = np.diff([key.t for key in pk.keys])
        assert len(pk.keys) >= 2 and gaps.min() >= 1.0 - 1e-6  # room for MotionBricks' 0.8 s minimum move
        r = tc.post("/v1/motionbricks/jobs", json={"mode": "keys", "keys": k["uris"]["keys.json"]})
        assert r.status_code == 202, r.text
        deadline = time.time() + 30
        while (j := tc.get(f"/v1/motionbricks/jobs/{r.json()['id']}").json())["status"] not in ("done", "failed") \
                and time.time() < deadline:
            time.sleep(0.05)
        assert j["status"] == "done", j
        m = F.load_motion(tc.get(j["urls"]["motion.npz"]).content)
        hits = m.meta.get("key_frames") or []
        assert len(hits) == len(pk.keys)
        for f, key in zip(hits, pk.keys):
            q = F.decode_inline_pose(key.extra["inline"])
            assert np.abs(np.abs(np.sum(m.local_rot[f, 1:] * q[1:], -1)) - 1).max() < 1e-3


def test_idle_unload_and_reload():
    with make_client(CHS_KIMODO_IDLE_UNLOAD_S="0.3") as tc:
        wait_ready(tc)
        deadline = time.time() + 10
        info = {}
        while time.time() < deadline:
            info = tc.get("/v1/kimodo/status").json()
            if info["model_state"] == "unloaded":
                break
            time.sleep(0.05)
        assert info["model_state"] == "unloaded" and info["worker"]["alive"] is False
        assert "unloaded" in tc.get("/v1/services/kimodo").json()["summary"]
        job = run_job(tc, prompts="wave", duration_s=1.0)  # the job loads it again
        assert job["timings"]["load_ms"] > 0
        assert tc.get("/v1/kimodo/status").json()["worker"]["loads"] >= 2


# ---------------------------------------------------------------------------- the conversion


def synthetic_77(seed: int = 0, frames: int = 40):
    r = mock.generate([{"text": "a person walks forward and waves", "duration": frames / 30}], seed)
    skel = r.pop("_skeleton")
    r.pop("segment_frames")
    return r, skel


def test_convert_reproduces_posed_joints():
    r, skel = synthetic_77(3)
    m = kimodo_to_motion(r, skel["joint_names"], skel["parents"], neutral_joints=skel["neutral_joints"])
    F.validate_motion(m)
    pos, _ = F.fk_world(m)
    idx = [skel["joint_names"].index(n) for n in F.SOMA30_JOINTS]
    assert np.abs(pos - r["posed_joints"][:, idx]).max() < 1e-4
    assert m.meta["source_joints"] == 77 and m.meta["rest_offset_jitter_m"] < 1e-4
    assert np.allclose(m.rest_local_rot, [0, 0, 0, 1])
    # without global rotations (FK from the local ones), and with a leading batch axis of one
    r2 = {k: v[None] for k, v in r.items() if k != "global_rot_mats"}
    m2 = kimodo_to_motion(r2, skel["joint_names"], skel["parents"])
    assert np.abs(F.fk_world(m2)[0] - r["posed_joints"][:, idx]).max() < 1e-4
    # the joints out of order: picked by name all the same
    order = np.random.RandomState(0).permutation(len(skel["joint_names"]))
    order = np.concatenate([[0], order[order != 0]])
    inv = np.argsort(order)
    names = [skel["joint_names"][i] for i in order]
    parents = [-1 if skel["parents"][i] < 0 else int(inv[skel["parents"][i]]) for i in order]
    r3 = {"posed_joints": r["posed_joints"][:, order], "local_rot_mats": r["local_rot_mats"][:, order]}
    m3 = kimodo_to_motion(r3, names, parents)
    assert np.abs(F.fk_world(m3)[0] - r["posed_joints"][:, idx]).max() < 1e-4


def test_convert_contacts_and_errors():
    r, skel = synthetic_77(1)
    T = r["posed_joints"].shape[0]
    native = np.zeros((T, 4), dtype=np.float32)
    native[::2] = 1
    m = kimodo_to_motion({**r, "foot_contacts": native}, skel["joint_names"], skel["parents"])
    assert np.array_equal(m.foot_contacts, native) and m.meta["foot_contacts"] == "kimodo"
    m = kimodo_to_motion({**r, "foot_contacts": np.zeros((T, 6))}, skel["joint_names"], skel["parents"])
    assert m.meta["foot_contacts"] == "estimated"
    # a foot standing still on the floor is in contact; one moving through the air isn't
    still = np.tile([[0.0, 0.08, 0.0]], (30, 1))
    moving = np.stack([np.zeros(30), 0.08 + 0.3 * np.sin(np.linspace(0, np.pi, 30)), np.linspace(0, 1.5, 30)], -1)
    c = estimate_contacts(np.stack([still, moving], 1), 30.0)
    assert c[:, 0].all() and c[5:-5, 1].sum() == 0
    with pytest.raises(ConvertError):
        kimodo_to_motion(r, [n.replace("LeftFoot", "LFoot") for n in skel["joint_names"]], skel["parents"])
    with pytest.raises(ConvertError):
        kimodo_to_motion({"posed_joints": r["posed_joints"]}, skel["joint_names"], skel["parents"])


def test_extract_keys_auto_and_facing():
    # turn on the spot: the hips' heading shows up in facing_deg
    r = mock.generate([{"text": "turn left", "duration": 2.0}], 0)
    skel = r.pop("_skeleton")
    m = kimodo_to_motion(r, skel["joint_names"], skel["parents"])
    pk = extract_keys(m, [0.0, 1.0], motion_uri="core://kimodo/jobs/abc/motion.npz")
    F.validate_posekeys(pk)
    assert pk.keys[0].facing_deg == pytest.approx(0.0, abs=1.0)
    assert 60 < pk.keys[1].facing_deg < 150  # turning left from +Z turns towards +X
    assert facing_deg(F.quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), np.pi / 2)) == pytest.approx(90.0)
    auto = extract_keys(m, "auto", max_keys=4)
    assert 1 <= len(auto.keys) <= 4 and all("inline" in k.pose for k in auto.keys)  # no URI: the pose is inline
    ts = [k.t for k in auto.keys]
    assert ts == sorted(ts)
    path = os.path.join(tempfile.mkdtemp(), "keys.json")
    F.save_posekeys(path, auto)
    assert len(F.load_posekeys(path).keys) == len(auto.keys)


def test_timeline_helpers():
    assert build_timeline("walk", None) == [{"text": "walk", "duration": 5.0}]
    assert build_timeline(["a", {"text": "b", "duration": 1}], 4) == [{"text": "a", "duration": 3.0}, {"text": "b", "duration": 1.0}]
    assert segment_frames([{"duration": 1}, {"duration": 1}], 55, 30).tolist() == [[0, 30], [30, 55]]
