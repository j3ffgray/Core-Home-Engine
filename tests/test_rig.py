"""The rigging service: GLB in, rigged GLB out.

Three layers:

* the GLB and rig maths on their own (no server): the rigged file keeps every material, texture and
  image, and the glTF spec's skinning puts every vertex back exactly where it was at rest;
* the service in mock mode (a stand-in skeleton, no WSL or GPU), through the REST API;
* the real runner code path against a stand-in Puppeteer (tests/fake_puppeteer), which takes
  Puppeteer's flags and writes Puppeteer's files, run with CHS_RIG_RUNNER=native.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.rig_sample import creature_glb, creature_skeleton, tricky_glb

LOCAL = ("127.0.0.1", 50000)
HERE = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def _restore_env():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def is_glb(data: bytes) -> bool:
    magic, version, length = struct.unpack("<III", data[:12])
    return magic == 0x46546C67 and version == 2 and length == len(data)


# ---------------------------------------------------------------------------- the GLB and the rig, no server


def rig_it(data: bytes, rig: dict | None = None):
    from chs_server.rig import glb, rigdata

    prep = glb.prepare(data)
    rig = rig or rigdata.mock_skeleton(prep.V)
    joints, weights = rigdata.top4(rigdata.geometric_skin(prep.V, rig))
    out, summary = glb.build_rigged_glb(prep, rig, joints, weights)
    return prep, rig, out, summary


def image_bytes(g) -> list[bytes]:
    out = []
    for im in g.gltf.get("images", []):
        bv = g.gltf["bufferViews"][im["bufferView"]]
        buf = g.buffers[bv.get("buffer", 0)]
        out.append(bytes(buf[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]))
    return out


def test_rigged_glb_keeps_the_look_and_binds_at_rest():
    from chs_server.rig import glb

    src = tricky_glb()
    prep, rig, out, summary = rig_it(src)
    assert is_glb(out)
    before, after = glb.read_glb(src), glb.read_glb(out)
    for key in ("materials", "textures", "images", "samplers", "cameras", "extensionsUsed", "extensionsRequired"):
        assert after.gltf.get(key) == before.gltf.get(key), key
    assert image_bytes(after) == image_bytes(before)
    # every vertex of every placed mesh (rotated parent, mirrored, quantized) is where it was
    rest = glb.rest_pose_positions(out)
    assert len(rest) == len(prep.items) == 3
    for (_, P), it in zip(rest, prep.items):
        assert np.abs(P - it.positions).max() < 1e-5
    # the file's own animation moved nodes that are now part of the rig: dropped, and said so
    assert "animations" not in after.gltf and summary["notes"]
    assert summary["transforms_baked"] == 3 and len(after.gltf["skins"]) == 1
    names = [n.get("name") for n in after.gltf["nodes"]]
    assert "Camera" in names and "Rig" in names and names.count("BoxA") == 1  # emptied mesh holders are gone
    # one skin, joints under Rig, weights normalised, JOINTS index real joints
    J = len(rig["names"])
    for n in after.gltf["nodes"]:
        if "mesh" in n:
            prim = after.gltf["meshes"][n["mesh"]]["primitives"][0]
            w = glb.read_accessor(after, prim["attributes"]["WEIGHTS_0"])
            j = glb.read_accessor(after, prim["attributes"]["JOINTS_0"])
            assert np.allclose(w.sum(1), 1, atol=1e-5) and j.max() < J and n["skin"] == 0


def test_mirrored_mesh_keeps_its_faces_outward():
    from chs_server.rig import glb

    _, _, out, _ = rig_it(tricky_glb())
    g = glb.read_glb(out)
    for n in g.gltf["nodes"]:
        if n.get("name") not in ("BoxA", "BoxMirror"):
            continue
        prim = g.gltf["meshes"][n["mesh"]]["primitives"][0]
        P = glb.read_accessor(g, prim["attributes"]["POSITION"]).astype(float)
        N = glb.read_accessor(g, prim["attributes"]["NORMAL"]).astype(float)
        T = glb.read_accessor(g, prim["indices"]).reshape(-1, 3)
        face = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        assert (np.sum(face * N[T[:, 0]], 1) > 0).all(), n["name"]


def test_trellis_style_glb_is_skinned_in_place():
    """One node, identity transform (what TRELLIS.2 writes): nothing is baked, the original accessors are reused."""
    from chs_server.rig import glb

    src = creature_glb()
    _, _, out, summary = rig_it(src, creature_skeleton())
    a, b = glb.read_glb(src).gltf, glb.read_glb(out).gltf
    assert summary["transforms_baked"] == 0
    pa, pb = a["meshes"][0]["primitives"][0]["attributes"], b["meshes"][0]["primitives"][0]["attributes"]
    assert {k: pb[k] for k in pa} == pa  # POSITION, NORMAL, TEXCOORD_0 untouched
    assert b["accessors"][pb["JOINTS_0"]]["componentType"] == 5121  # under 256 joints: one byte per index
    wa = b["accessors"][pb["WEIGHTS_0"]]
    assert wa["componentType"] == 5123 and wa["normalized"] is True  # 16-bit weights, exactly 65535 per vertex
    g = glb.read_glb(out)
    raw = glb._view(g, wa["bufferView"], wa.get("byteOffset", 0), np.dtype(np.uint16), 4, wa["count"])
    assert (raw.astype(np.int64).sum(1) == 65535).all()


def test_labels_and_ik_chains_for_a_biped():
    from chs_server.rig import glb, rigdata

    prep = glb.prepare(creature_glb())
    doc = rigdata.rig_document(creature_skeleton(), prep.V.min(0), prep.V.max(0), source_file="c.glb", approach={},
                               skin_source="geometric", files={}, mesh={})
    labels = {j["name"]: (j["label"], j["side"]) for j in doc["skeleton"]["joints"]}
    assert labels["hip"] == ("root", "C") and labels["l_elbow"] == ("arm", "L") and labels["r_knee"] == ("leg", "R")
    assert labels["head_top"][0] == "head"
    chains = {c["name"]: c for c in doc["ik_chains"]}
    assert {"spine", "arm.L", "arm.R", "leg.L", "leg.R"} <= set(chains)
    leg = chains["leg.L"]
    assert leg["bones"] == ["j11_l_thigh", "j12_l_knee", "j13_l_foot"] and leg["ik_bone_count"] == 2
    assert leg["effector_bone"] == "j13_l_foot" and leg["attach_to_bone"] == "j00_hip"
    assert leg["pole"]["bone"] == "j12_l_knee" and leg["pole"]["direction"][2] > 0.9  # the knee bends forward
    assert chains["spine"]["bones"][0] == "j00_hip" and chains["spine"]["bones"][-1] == "j04_head_top"


def test_rig_txt_is_repaired_into_one_tree(tmp_path):
    from chs_server.rig import rigdata

    f = tmp_path / "x_pred.txt"
    f.write_text("joints a 0 0 0\njoints b 0 1 0\njoints c 1 0 0\njoints d 2 0 0\nroot a\n"
                 "hier a b\nhier c d\nhier d c\n")  # c and d: a cycle, cut off from the root
    r = rigdata.parse_rig_txt(f)
    assert r["root"] == 0 and r["parents"][0] == -1 and r["parents"][1] == 0
    for i in range(len(r["names"])):  # every joint reaches the root
        seen, j = set(), i
        while j != -1:
            assert j not in seen
            seen.add(j)
            j = r["parents"][j]


@pytest.mark.parametrize("data, expect", [
    (b"hello", "too short"),
    (b'{"asset": {"version": "2.0"}}' + b" " * 20, "JSON glTF"),
])
def test_not_a_glb_is_explained(data, expect):
    from chs_server.rig import glb

    with pytest.raises(glb.GlbError, match=expect):
        glb.read_glb(data)


def _with_json(src: bytes, edit) -> bytes:
    n = struct.unpack_from("<I", src, 12)[0]
    gltf = json.loads(src[20:20 + n])
    edit(gltf)
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    rest = src[20 + n:]
    return struct.pack("<III", 0x46546C67, 2, 20 + len(js) + len(rest)) + struct.pack("<II", len(js), 0x4E4F534A) + js + rest


def test_compressed_or_split_glbs_are_explained():
    from chs_server.rig import glb

    draco = _with_json(creature_glb(), lambda g: g.update(extensionsUsed=["KHR_draco_mesh_compression"]))
    with pytest.raises(glb.GlbError, match="Draco"):
        glb.read_glb(draco)
    split = _with_json(creature_glb(), lambda g: g["buffers"].append({"uri": "textures.bin", "byteLength": 4}))
    with pytest.raises(glb.GlbError, match="outside file"):
        glb.read_glb(split)


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="runs the WSL step script with a Linux bash")
def test_wsl_step_script_runs(tmp_path):
    """The script CORE writes for WSL, run by bash: finds Puppeteer, the job's files and the Python."""
    from chs_server.config import Settings
    from chs_server.rig import glb
    from chs_server.rig.puppeteer import PuppeteerRunner

    pup = fake_puppeteer(tmp_path)
    job = tmp_path / "job0123456789"
    (job / "mesh").mkdir(parents=True)
    prep = glb.prepare(creature_glb())
    glb.write_obj(job / "mesh" / "model.obj", prep.V, prep.F)
    runner = PuppeteerRunner(Settings(rig_runner="wsl", rig_puppeteer_dir=str(pup), rig_python=sys.executable))
    (job / "skeleton.sh").write_text(runner._script(*runner.skeleton_args(seed=3)), newline="\n")
    r = subprocess.run(["bash", "./skeleton.sh"], cwd=job, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(pup)})
    assert r.returncode == 0, r.stdout + r.stderr
    assert (job / "skeleton" / "joint_diverse" / "model_pred.txt").exists()


# ---------------------------------------------------------------------------- the service, mock mode


def make_client(**env: str) -> TestClient:
    os.environ.update({
        "CHS_MOCK": "true", "CHS_API_KEY": "", "CHS_ADMIN_KEY": "", "CHS_AMARAN_ENABLED": "false",
        "CHS_HA_ENABLED": "false", "CHS_STORE_ENABLED": "false", "CHS_CLEF_ENABLED": "false",
        "CHS_TRACK_ENABLED": "false", "CHS_IMAGE_ENABLED": "false", "CHS_MESH_ENABLED": "false",
        "CHS_RIG_ENABLED": "true", "CHS_RIG_MOCK_DELAY_S": "0.1", "CHS_RIG_MIN_FREE_GB": "0",
        "CHS_DATA_DIR": tempfile.mkdtemp(prefix="clefserver-test-"), **env,
    })
    from chs_server.config import get_settings

    get_settings.cache_clear()
    from chs_server.main import app

    return TestClient(app, client=LOCAL)


def wait_health(tc: TestClient, want=("ok",), timeout: float = 30) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = tc.get("/v1/services/rig").json()
        if s["state"] == "running" and s["health"] in want:
            return s
        time.sleep(0.1)
    raise AssertionError(f"rig service never got to {want}: {s}")


def wait_job(tc: TestClient, job_id: str, timeout: float = 60) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = tc.get(f"/v1/rig/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} didn't finish: {job}")


@pytest.fixture
def tc():
    with make_client() as client:
        wait_health(client)
        yield client


def test_service_listed_and_page(tc):
    s = tc.get("/v1/services/rig").json()
    assert s["name"] == "Rigging" and s["details"]["mock"] is True and s["details"]["approach"]["id"] == "joint_diverse"
    assert tc.get("/ui/rig").status_code == 200


def test_upload_body_returns_a_rigged_glb_and_rig_files(tc):
    r = tc.post("/v1/rig/jobs?name=creature.glb&seed=7", content=creature_glb(), headers={"Content-Type": "model/gltf-binary"})
    assert r.status_code == 202, r.text
    job = wait_job(tc, r.json()["id"])
    assert job["status"] == "done", job
    assert job["params"] == {"approach": "joint_diverse", "seed": 7, "skinning": True}
    assert set(job["urls"]) >= {"rigged.glb", "rig.json", "rig.txt", "input.glb"}
    assert job["stats"]["joints"] >= 2 and job["stats"]["skin_weights"] == "geometric" and job["progress"] == 1.0
    glb = tc.get(job["urls"]["rigged.glb"])
    assert glb.headers["content-type"] == "model/gltf-binary" and is_glb(glb.content)
    doc = tc.get(job["urls"]["rig.json"]).json()
    assert doc["format"] == "core-rig" and doc["source_file"] == "creature.glb" and doc["ik_chains"]
    from chs_server.rig import glb as G

    rig_node = next(n for n in G.read_glb(glb.content).gltf["nodes"] if n.get("name") == "Rig")
    assert rig_node["extras"]["core_rig"]["skeleton"]["joint_count"] == doc["skeleton"]["joint_count"]
    z = zipfile.ZipFile(io.BytesIO(tc.get(f"/v1/rig/jobs/{job['id']}/bundle.zip").content))
    assert sorted(z.namelist()) == ["creature_rig.json", "creature_rig.txt", "creature_rigged.glb"]
    assert tc.get(f"/v1/rig/jobs/{job['id']}/nope.txt").status_code == 404
    assert tc.get("/v1/rig/jobs").json()["jobs"][0]["id"] == job["id"]


def test_form_and_json_uploads(tc):
    r = tc.post("/v1/rig/jobs", files={"file": ("robot.glb", tricky_glb(), "model/gltf-binary")}, data={"skinning": "false"})
    assert r.status_code == 202, r.text
    assert r.json()["name"] == "robot.glb" and r.json()["params"]["skinning"] is False
    r2 = tc.post("/v1/rig/jobs", json={"glb": "data:model/gltf-binary;base64," + base64.b64encode(creature_glb()).decode(),
                                       "name": "c.glb", "seed": 3})
    assert r2.status_code == 202, r2.text
    for jid in (r.json()["id"], r2.json()["id"]):
        assert wait_job(tc, jid)["status"] == "done"


def test_generate_returns_the_glb_or_a_zip(tc):
    r = tc.post("/v1/rig/generate?name=c.glb", content=creature_glb())
    assert r.status_code == 200 and is_glb(r.content), r.text[:300]
    assert int(r.headers["x-rig-joints"]) >= 2 and r.headers["x-rig-json"].endswith("/rig.json")
    z = tc.post("/v1/rig/generate?format=zip", content=creature_glb())
    assert z.headers["content-type"] == "application/zip" and len(zipfile.ZipFile(io.BytesIO(z.content)).namelist()) == 3


def test_rig_a_3d_mesh_job(tc):
    from chs_server.config import get_settings

    d = get_settings().mesh_path / "abc123def456"
    d.mkdir(parents=True)
    (d / "model.glb").write_bytes(creature_glb())
    r = tc.post("/v1/rig/jobs", json={"mesh_job": "abc123def456"})
    assert r.status_code == 202, r.text
    job = wait_job(tc, r.json()["id"])
    assert job["status"] == "done" and job["source"] == "mesh" and job["mesh_job"] == "abc123def456"
    assert tc.post("/v1/rig/jobs", json={"mesh_job": "nope00000000"}).status_code == 404


def test_validation(tc):
    bad = tc.post("/v1/rig/jobs", content=b"this is not a glb file at all")
    assert bad.status_code == 400 and "GLB" in bad.json()["error"]["message"]
    assert tc.post("/v1/rig/jobs", content=b"").status_code == 400
    both = tc.post("/v1/rig/jobs", json={"glb": "AAAA", "mesh_job": "abc"})
    assert both.status_code == 400 and "exactly one" in both.json()["error"]["message"]
    assert tc.post("/v1/rig/jobs", json={"glb": "%%%"}).status_code == 400


def test_upload_limit():
    with make_client(CHS_RIG_MAX_UPLOAD_MB="0.001") as c:
        wait_health(c)
        r = c.post("/v1/rig/jobs", content=creature_glb())
        assert r.status_code == 413 and "CHS_RIG_MAX_UPLOAD_MB" in r.json()["error"]["message"]


def test_history_survives_a_restart(tc):
    job = wait_job(tc, tc.post("/v1/rig/jobs", content=creature_glb()).json()["id"])
    assert tc.post("/v1/services/rig/stop?wait=true").status_code == 200
    assert tc.get("/v1/rig/jobs").status_code == 503
    assert tc.post("/v1/services/rig/start?wait=true").status_code == 200
    wait_health(tc)
    again = tc.get(f"/v1/rig/jobs/{job['id']}").json()
    assert again["status"] == "done" and is_glb(tc.get(again["urls"]["rigged.glb"]).content)
    assert tc.delete(f"/v1/rig/jobs/{job['id']}").status_code == 200
    assert tc.get(f"/v1/rig/jobs/{job['id']}").status_code == 404


def test_gpu_overview_has_a_rig_row(tc):
    rows = {r["id"]: r for r in tc.get("/v1/system/gpu").json()["services"]}
    assert rows["rig"]["external"] is True and rows["rig"]["unit"] == "rigs"


# ---------------------------------------------------------------------------- the real runner, a stand-in Puppeteer


def fake_puppeteer(tmp_path: Path) -> Path:
    pup = tmp_path / "Puppeteer"
    shutil.copytree(HERE / "fake_puppeteer", pup)
    for f in ("skeleton/skeleton_ckpts/puppeteer_skeleton_w_diverse_pose.pth",
              "skinning/skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth"):
        (pup / f).parent.mkdir(parents=True, exist_ok=True)
        (pup / f).write_bytes(b"")
    return pup


def puppeteer_client(tmp_path: Path, **env: str) -> TestClient:
    pup = fake_puppeteer(tmp_path)
    os.environ["PYTHONPATH"] = str(pup)  # its stand-in torch.distributed.run, for the skinning step
    return make_client(CHS_RIG_MOCK="false", CHS_RIG_RUNNER="native", CHS_RIG_PUPPETEER_DIR=str(pup),
                       CHS_RIG_PYTHON=sys.executable, **env)


def test_puppeteer_steps_end_to_end(tmp_path):
    with puppeteer_client(tmp_path) as c:
        s = wait_health(c)
        assert s["details"]["puppeteer"]["runner"] == "native"
        job = wait_job(c, c.post("/v1/rig/jobs?name=robot.glb", content=tricky_glb()).json()["id"])
        assert job["status"] == "done", job
        assert job["stats"]["skin_weights"] == "puppeteer" and job["stats"]["skin_note"] is None
        assert job["stats"]["joints"] == 9 and {"skeleton.log", "skinning.log"} <= set(job["urls"])
        log = c.get(job["urls"]["skeleton.log"]).text
        assert "--joint_token" in log and "puppeteer_skeleton_w_diverse_pose.pth" in log and "--num_beams 1" in log
        assert job["timings"]["skeleton_ms"] > 0 and job["timings"]["skinning_ms"] > 0


def test_skinning_failure_falls_back_to_geometric_weights(tmp_path):
    os.environ["FAKE_PUPPETEER_FAIL"] = "skinning"
    with puppeteer_client(tmp_path) as c:
        wait_health(c)
        job = wait_job(c, c.post("/v1/rig/jobs", content=creature_glb()).json()["id"])
        assert job["status"] == "done" and job["stats"]["skin_weights"] == "geometric"
        assert "skinning step failed" in job["stats"]["skin_note"] and "fake skinning failure" in job["stats"]["skin_log_tail"]


def test_skeleton_failure_reports_the_log(tmp_path):
    os.environ["FAKE_PUPPETEER_FAIL"] = "skeleton"
    with puppeteer_client(tmp_path) as c:
        wait_health(c)
        job = wait_job(c, c.post("/v1/rig/jobs", content=creature_glb()).json()["id"])
        assert job["status"] == "failed" and job["error"]["code"] == "puppeteer_failed" and job["error"]["stage"] == "skeleton"
        assert "out of memory" in job["error"]["log"] and "skeleton.log" in job["urls"]
        g = c.post("/v1/rig/generate", content=creature_glb())
        assert g.status_code == 502 and g.json()["error"]["code"] == "puppeteer_failed"


def test_cancel_stops_a_running_step(tmp_path):
    os.environ["FAKE_PUPPETEER_SLEEP"] = "30"
    with puppeteer_client(tmp_path) as c:
        wait_health(c)
        jid = c.post("/v1/rig/jobs", content=creature_glb()).json()["id"]
        deadline = time.time() + 10
        while c.get(f"/v1/rig/jobs/{jid}").json()["stage"] != "skeleton" and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)
        t0 = time.time()
        c.post(f"/v1/rig/jobs/{jid}/cancel")
        job = wait_job(c, jid, timeout=15)
        assert job["status"] == "cancelled" and time.time() - t0 < 10


def test_missing_puppeteer_says_what_to_do(tmp_path):
    with make_client(CHS_RIG_MOCK="false", CHS_RIG_RUNNER="native", CHS_RIG_PUPPETEER_DIR=str(tmp_path / "nowhere"),
                     CHS_RIG_PYTHON=sys.executable) as c:
        s = wait_health(c, want=("error",))
        assert "Puppeteer isn't ready" in s["summary"] and "nowhere" in s["summary"]
        r = c.post("/v1/rig/jobs", content=creature_glb())
        assert r.status_code == 503 and "Puppeteer" in r.json()["error"]["message"]
