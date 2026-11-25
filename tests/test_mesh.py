"""The 3D mesh service end to end, with the worker process in mock mode (no GPU, no TRELLIS.2).

The worker really is started as a separate process and spoken to over HTTP, exactly as with
TRELLIS.2; only its insides are fake (it writes a small valid GLB).
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import signal
import struct
import tempfile
import time

import pytest
from fastapi.testclient import TestClient

LOCAL = ("127.0.0.1", 50000)


@pytest.fixture(autouse=True)
def _restore_env():
    """make_client() sets CLEF_* variables; put them back so later test files see their own defaults."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def make_client(**env: str) -> TestClient:
    os.environ.update({
        "CLEF_MOCK": "true", "CLEF_API_KEY": "", "CLEF_ADMIN_KEY": "", "CLEF_AMARAN_ENABLED": "false",
        "CLEF_HA_ENABLED": "false", "CLEF_STORE_ENABLED": "false", "CLEF_MODEL_ENABLED": "false",
        "CLEF_TRACK_ENABLED": "false", "CLEF_IMAGE_ENABLED": "true", "CLEF_MESH_ENABLED": "true",
        "CLEF_MESH_MOCK_DELAY_S": "0.2", "CLEF_DATA_DIR": tempfile.mkdtemp(prefix="clefserver-test-"), **env,
    })
    from clef_server.config import get_settings

    get_settings.cache_clear()
    from clef_server.main import app

    return TestClient(app, client=LOCAL)


def wait_ready(tc: TestClient, timeout: float = 20) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = tc.get("/v1/services/mesh").json()
        if s["state"] == "running" and s["health"] == "ok":
            return s
        time.sleep(0.1)
    raise AssertionError(f"mesh service never became ready: {s}")


@pytest.fixture
def tc():
    with make_client() as client:
        wait_ready(client)
        yield client


def png(size=(96, 96), color=(200, 40, 40), mode="RGB") -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new(mode, size, color if mode == "RGB" else (*color, 128)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def wait_job(tc: TestClient, job_id: str, timeout: float = 20) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = tc.get(f"/v1/mesh/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} didn't finish: {job}")


def is_glb(data: bytes) -> bool:
    magic, version, length = struct.unpack("<III", data[:12])
    return magic == 0x46546C67 and version == 2 and length == len(data)


def test_service_listed_and_page(tc):
    s = tc.get("/v1/services/mesh").json()
    assert s["name"] == "3D meshes" and s["details"]["mock"] is True and s["details"]["worker"]["alive"] is True
    assert tc.get("/ui/mesh").status_code == 200
    assert tc.get("/static/vendor/three/three.module.min.js").status_code == 200
    assert tc.get("/static/vendor/three/addons/loaders/GLTFLoader.js").status_code == 200


def test_image_to_mesh(tc):
    r = tc.post("/v1/mesh/jobs", json={"image": png(), "resolution": "512", "seed": 5})
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["mode"] == "image" and job["params"]["pipeline_type"] == "512" and job["params"]["seed"] == 5
    done = wait_job(tc, job["id"])
    assert done["status"] == "done", done
    assert set(done["urls"]) >= {"model.glb", "input.png", "prepared.png", "upload.png"}
    assert done["stats"]["vertices"] > 100 and done["timings"]["job_ms"] > 0 and done["progress"] == 1.0
    glb = tc.get(done["urls"]["model.glb"])
    assert glb.headers["content-type"] == "model/gltf-binary" and is_glb(glb.content)
    assert tc.get(done["urls"]["prepared.png"]).headers["content-type"] == "image/png"
    assert tc.get(f"/v1/mesh/jobs/{job['id']}/nope.txt").status_code == 404
    listed = tc.get("/v1/mesh/jobs").json()["jobs"]
    assert listed[0]["id"] == job["id"]


def test_progress_is_reported_while_running():
    with make_client(CLEF_MESH_MOCK_DELAY_S="2.5") as tc:
        wait_ready(tc, 30)
        job = tc.post("/v1/mesh/jobs", json={"image": png()}).json()
        seen = set()
        deadline = time.time() + 20
        while time.time() < deadline:
            j = tc.get(f"/v1/mesh/jobs/{job['id']}").json()
            if j["status"] == "running" and j["stage"]:
                seen.add(j["stage"])
                assert 0 <= j["progress"] <= 1
            if j["status"] == "done":
                break
            time.sleep(0.05)
        assert j["status"] == "done"
        assert len(seen & {"structure", "shape", "texture", "export"}) >= 2, seen


def test_text_to_mesh_goes_through_klein(tc):
    job = tc.post("/v1/mesh/jobs", json={"prompt": "a small brass teapot", "resolution": "1024"}).json()
    assert job["mode"] == "text"
    done = wait_job(tc, job["id"])
    assert done["status"] == "done", done
    assert "a small brass teapot" in done["image_prompt"] and "single complete object" in done["image_prompt"]
    assert "input.png" in done["urls"] and "upload.png" not in done["urls"] and done["timings"]["image_ms"] >= 0


def test_text_and_image_edits_first(tc):
    job = tc.post("/v1/mesh/jobs", json={"prompt": "make it blue", "image": png(), "raw_prompt": True}).json()
    assert job["mode"] == "text+image"
    done = wait_job(tc, job["id"])
    assert done["status"] == "done" and done["image_prompt"] == "make it blue"
    assert {"upload.png", "input.png"} <= set(done["urls"])


def test_prompt_needs_image_generation():
    with make_client(CLEF_IMAGE_ENABLED="false") as tc:
        wait_ready(tc)
        r = tc.post("/v1/mesh/jobs", json={"prompt": "a chair"})
        assert r.status_code == 503 and r.json()["error"]["code"] == "service_stopped"
        assert "Image generation" in r.json()["error"]["message"]
        assert tc.post("/v1/mesh/jobs", json={"image": png()}).status_code == 202  # pictures still work


def test_validation(tc):
    assert tc.post("/v1/mesh/jobs", json={}).status_code == 400
    assert tc.post("/v1/mesh/jobs", json={"image": png(), "resolution": "777"}).status_code == 422
    assert tc.post("/v1/mesh/jobs", json={"image": png(), "texture_size": 3000}).status_code == 400
    assert tc.post("/v1/mesh/jobs", json={"image": "not base64!"}).status_code == 400
    assert tc.get("/v1/mesh/jobs/doesnotexist").status_code == 404


def test_alpha_is_kept(tc):
    job = tc.post("/v1/mesh/jobs", json={"image": png(mode="RGBA")}).json()
    wait_job(tc, job["id"])
    from PIL import Image

    data = tc.get(f"/v1/mesh/jobs/{job['id']}/input.png").content
    assert Image.open(io.BytesIO(data)).mode == "RGBA"


def test_generate_returns_the_glb(tc):
    r = tc.post("/v1/mesh/generate", json={"image": png(), "seed": 9})
    assert r.status_code == 200 and is_glb(r.content)
    assert r.headers["x-mesh-seed"] == "9" and r.headers["x-mesh-job"]


def test_form_upload(tc):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 200, 10)).save(buf, "JPEG")
    r = tc.post("/v1/mesh/jobs/form", files={"image": ("chair.jpg", buf.getvalue(), "image/jpeg")},
                data={"resolution": "512", "remesh": "false", "seed": "3"})
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["params"]["remesh"] is False and job["params"]["seed"] == 3
    assert wait_job(tc, job["id"])["status"] == "done"


def test_queue_and_cancel():
    with make_client(CLEF_MESH_MOCK_DELAY_S="3") as tc:
        wait_ready(tc, 30)
        first = tc.post("/v1/mesh/jobs", json={"image": png()}).json()
        second = tc.post("/v1/mesh/jobs", json={"image": png()}).json()
        assert second["queue_position"] in (1, 2)
        assert tc.post(f"/v1/mesh/jobs/{second['id']}/cancel").json()["status"] == "cancelled"
        time.sleep(0.6)  # let the first one get going, then cancel it mid-run
        assert tc.post(f"/v1/mesh/jobs/{first['id']}/cancel").status_code == 200
        done = wait_job(tc, first["id"])
        assert done["status"] == "cancelled", done
        assert tc.delete(f"/v1/mesh/jobs/{first['id']}").status_code == 200
        assert tc.get(f"/v1/mesh/jobs/{first['id']}").status_code == 404


def test_stop_ends_the_worker_and_history_survives(tc):
    job = tc.post("/v1/mesh/jobs", json={"image": png()}).json()
    wait_job(tc, job["id"])
    pid = tc.get("/v1/services/mesh").json()["details"]["worker"]["pid"]
    assert tc.post("/v1/services/mesh/stop?wait=true").json()["state"] == "stopped"
    assert tc.post("/v1/mesh/jobs", json={"image": png()}).status_code == 503
    if os.name != "nt":  # on Windows os.kill(pid, 0) would terminate the process rather than probe it
        with pytest.raises(OSError):
            for _ in range(50):
                os.kill(pid, 0)  # raises once the process is gone
                time.sleep(0.1)
    assert tc.post("/v1/services/mesh/start?wait=true").json()["state"] == "running"
    wait_ready(tc)
    assert any(j["id"] == job["id"] and j["status"] == "done" for j in tc.get("/v1/mesh/jobs").json()["jobs"])
    assert is_glb(tc.get(f"/v1/mesh/jobs/{job['id']}/model.glb").content)


@pytest.mark.skipif(os.name == "nt", reason="uses SIGKILL")
def test_crashed_worker_is_restarted(tc):
    pid = tc.get("/v1/services/mesh").json()["details"]["worker"]["pid"]
    os.kill(pid, signal.SIGKILL)
    deadline = time.time() + 20
    while time.time() < deadline:
        d = tc.get("/v1/services/mesh").json()
        if d["health"] == "ok" and d["details"]["worker"]["pid"] not in (None, pid):
            break
        time.sleep(0.1)
    assert d["details"]["worker"]["restarts"] == 1 and d["health"] == "ok", d
    job = tc.post("/v1/mesh/jobs", json={"image": png()}).json()
    assert wait_job(tc, job["id"])["status"] == "done"


def test_gpu_overview_has_a_mesh_row(tc):
    rows = {r["id"]: r for r in tc.get("/v1/system/gpu").json()["services"]}
    assert rows["mesh"]["external"] is True and rows["mesh"]["unit"] == "meshes"


def test_missing_environment_says_what_to_do():
    from clef_server.config import Settings
    from clef_server.mesh.engine import WorkerProcess

    s = Settings(mock=False, mesh_mock=None, mesh_python=os.path.join(tempfile.gettempdir(), "no-such", "python.exe"))
    w = WorkerProcess(s, lambda e: None, lambda c: None)
    with pytest.raises(FileNotFoundError, match="setup-mesh.cmd"):
        asyncio.run(w.start())


def test_worker_rejects_a_bad_token_and_follows_core_out():
    import httpx
    import json
    import subprocess
    import sys

    from clef_server.mesh import worker as worker_mod

    # stands in for CORE: when this process ends, the worker must end too (it watches --parent-pid, not stdin)
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    proc = subprocess.Popen([sys.executable, worker_mod.__file__, "--mock", "--mock-delay", "0", "--token", "right",
                             "--parent-pid", str(parent.pid)],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        line = proc.stdout.readline().decode()
        assert line.startswith(worker_mod.EVENT_PREFIX)
        port = json.loads(line[len(worker_mod.EVENT_PREFIX):])["port"]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as c:
            assert c.get("/status", headers={"X-Worker-Token": "wrong"}).status_code == 401
            assert c.get("/status", headers={"X-Worker-Token": "right"}).json()["protocol"] == 1
        assert proc.poll() is None
        parent.kill()
        parent.wait()
        assert proc.wait(10) == 0
    finally:
        for p in (proc, parent):
            if p.poll() is None:
                p.kill()


def test_loading_steps_are_reported_and_a_stuck_load_gives_up(tmp_path):
    """The worker says what it is doing while it loads; if it never finishes, the service says where it stopped."""
    import shutil
    import sys

    from clef_server.mesh import worker as worker_mod

    hang = tmp_path / "trellis"
    shutil.copytree(FAKE, hang)
    (hang / "trellis2" / "pipelines" / "__init__.py").write_text("import time\ntime.sleep(600)\n")
    os.environ["FAKE_WORKER_DIR"] = os.path.dirname(worker_mod.__file__)
    with make_client(CLEF_MESH_MOCK="false", CLEF_MESH_PYTHON=sys.executable, CLEF_MESH_TRELLIS_DIR=str(hang),
                     CLEF_MESH_LOAD_TIMEOUT_S="4") as tc:
        deadline = time.time() + 3
        while time.time() < deadline:
            s = tc.get("/v1/services/mesh").json()
            if "importing TRELLIS.2" in s["summary"]:
                break
            time.sleep(0.1)
        assert s["health"] == "busy" and "importing TRELLIS.2" in s["summary"], s
        job = tc.post("/v1/mesh/jobs", json={"image": png()}).json()
        assert job["status"] == "queued" and "importing TRELLIS.2" in job["waiting_for"]
        deadline = time.time() + 15
        while time.time() < deadline:
            s = tc.get("/v1/services/mesh").json()
            if s["health"] == "error":
                break
            time.sleep(0.2)
        assert s["health"] == "error" and "still loading" in s["summary"] and "importing TRELLIS.2" in s["summary"], s
        assert s["details"]["worker"]["alive"] is False
        assert wait_job(tc, job["id"])["status"] == "failed"
        logs = tc.get("/v1/services/mesh/logs?limit=200").json()["lines"]
        text = " ".join(str(line) for line in logs)
        assert "[worker] importing PyTorch" in text and "[worker] importing TRELLIS.2" in text


# ---------------------------------------------------------------- the real TRELLIS.2 code path, faked underneath

FAKE = os.path.join(os.path.dirname(__file__), "fake_trellis")


def test_real_worker_path_with_stand_in_packages(tmp_path):
    """The worker's non-mock code (backend pick, model load, sampler progress hook, GLB export arguments),
    run through CORE with stand-in torch / trellis2 / o_voxel packages instead of the real ones."""
    import json
    import sys

    from clef_server.mesh import worker as worker_mod

    log = tmp_path / "pipeline.json"
    os.environ.update({"FAKE_WORKER_DIR": os.path.dirname(worker_mod.__file__), "FAKE_PIPELINE_LOG": str(log),
                       "FAKE_STEP_S": "0.25"})  # each stage outlasts the 0.4 s status poll
    with make_client(CLEF_MESH_MOCK="false", CLEF_MESH_PYTHON=sys.executable, CLEF_MESH_TRELLIS_DIR=FAKE,
                     CLEF_MESH_MIN_FREE_GB="10") as tc:
        d = wait_ready(tc)["details"]
        assert d["mock"] is False
        assert d["worker"]["versions"]["attention"] == "xformers" and d["worker"]["versions"]["sparse_conv"] == "flex_gemm"
        job = tc.post("/v1/mesh/jobs", json={"image": png(), "resolution": "1536", "seed": 11, "steps": 4,
                                             "texture_size": 4096, "decimation_target": 250000, "remesh": False}).json()
        stages = set()
        while True:
            j = tc.get(f"/v1/mesh/jobs/{job['id']}").json()
            if j["status"] == "running" and j["stage"]:
                stages.add(j["stage"])
            if j["status"] in ("done", "failed", "cancelled"):
                break
            time.sleep(0.03)
        assert j["status"] == "done", j
        assert {"structure", "shape", "texture"} <= stages, stages
        assert j["stats"]["peak_gpu_bytes"] == int(7.5e9) and j["stats"]["vertices"] == 642
        assert {"structure_ms", "shape_ms", "texture_ms", "export_ms", "total_ms"} <= set(j["timings"])
        ran = json.loads(log.read_text())
        assert ran == {"seed": 11, "pipeline_type": "1536_cascade", "ss": {"steps": 4}, "shape": {"steps": 4},
                       "tex": {"steps": 4}, "low_vram": True}
        from pathlib import Path

        args_file = next((Path(os.environ["CLEF_DATA_DIR"]) / "mesh").glob("*/model.glb.args.json"))
        export = json.loads(args_file.read_text())  # what the worker passed to o_voxel.postprocess.to_glb
        assert export["texture_size"] == 4096 and export["decimation_target"] == 250000 and export["remesh"] is False
        assert export["extension_webp"] is True
        rows = {r["id"]: r for r in tc.get("/v1/system/gpu").json()["services"]}
        assert rows["mesh"]["weights_gb"] == 1.5  # the worker's reserved memory, reported over HTTP
        card = tc.get("/v1/system/gpu").json()["card"]
        assert card["available"] and card["name"] == "Fake RTX"  # no torch in CORE: the worker's view of the card


def test_real_worker_refuses_when_the_gpu_is_full():
    import sys

    from clef_server.mesh import worker as worker_mod

    os.environ.update({"FAKE_WORKER_DIR": os.path.dirname(worker_mod.__file__), "FAKE_TORCH_FREE_GB": "3"})
    with make_client(CLEF_MESH_MOCK="false", CLEF_MESH_PYTHON=sys.executable, CLEF_MESH_TRELLIS_DIR=FAKE,
                     CLEF_MESH_MIN_FREE_GB="10") as tc:
        wait_ready(tc)
        job = tc.post("/v1/mesh/jobs", json={"image": png()}).json()
        j = wait_job(tc, job["id"])
        assert j["status"] == "failed" and j["error"]["code"] == "gpu_busy" and "3.0 GB" in j["error"]["message"]


def test_missing_extension_is_explained(tmp_path):
    import shutil
    import sys

    broken = tmp_path / "trellis"
    shutil.copytree(FAKE, broken)
    shutil.rmtree(broken / "o_voxel")
    with make_client(CLEF_MESH_MOCK="false", CLEF_MESH_PYTHON=sys.executable, CLEF_MESH_TRELLIS_DIR=str(broken)) as tc:
        deadline = time.time() + 20
        while time.time() < deadline:
            s = tc.get("/v1/services/mesh").json()
            if s["health"] == "error":
                break
            time.sleep(0.1)
        assert s["health"] == "error" and "setup-mesh.cmd" in s["summary"] and "o_voxel" in s["summary"], s
        r = tc.post("/v1/mesh/jobs", json={"image": png()})
        assert r.status_code == 503


def test_dinov3_compat_for_transformers_5():
    """TRELLIS.2 reads DINOv3's layers as model.layer; transformers 5 moved them to model.model.layer."""
    from types import SimpleNamespace

    from clef_server.mesh.worker import dinov3_compat

    class Module:  # resolves attributes like torch.nn.Module: registered submodules live in _modules
        def __init__(self, **children):
            object.__setattr__(self, "_modules", dict(children))

        def __getattr__(self, name):
            try:
                return self.__dict__["_modules"][name]
            except KeyError:
                raise AttributeError(name) from None

    layers = ["layer0", "layer1"]
    v5 = Module(embeddings="e", model=Module(layer=layers))  # transformers 5 layout
    pipeline = SimpleNamespace(image_cond_model=SimpleNamespace(model=v5))
    assert dinov3_compat(pipeline) is True
    assert v5.layer is layers and "layer" not in v5._modules  # an alias, not a second registered copy
    assert dinov3_compat(pipeline) is False  # already fine now

    v4 = Module(embeddings="e", layer=layers)  # transformers 4 layout: left alone
    assert dinov3_compat(SimpleNamespace(image_cond_model=SimpleNamespace(model=v4))) is False
    assert dinov3_compat(SimpleNamespace()) is False


def test_cumesh_running_out_once_is_retried_after_freeing_the_cache():
    """CuMesh allocates outside PyTorch; when PyTorch's cache holds the card, its first try can fail."""
    import sys

    from clef_server.mesh import worker as worker_mod

    os.environ.update({"FAKE_WORKER_DIR": os.path.dirname(worker_mod.__file__), "FAKE_FILL_OOM_ONCE": "1"})
    with make_client(CLEF_MESH_MOCK="false", CLEF_MESH_PYTHON=sys.executable, CLEF_MESH_TRELLIS_DIR=FAKE) as tc:
        wait_ready(tc)
        job = wait_job(tc, tc.post("/v1/mesh/jobs", json={"image": png()}).json()["id"])
        assert job["status"] == "done", job
        text = " ".join(str(line) for line in tc.get("/v1/services/mesh/logs?limit=300").json()["lines"])
        assert "Mesh.fill_holes ran out of GPU memory" in text and "trying once more" in text


def test_a_gpu_failure_explains_itself_and_restarts_the_worker_clean():
    import sys

    from clef_server.mesh import worker as worker_mod

    os.environ.update({"FAKE_WORKER_DIR": os.path.dirname(worker_mod.__file__), "FAKE_RUN_CUDA_OOM": "1"})
    with make_client(CLEF_MESH_MOCK="false", CLEF_MESH_PYTHON=sys.executable, CLEF_MESH_TRELLIS_DIR=FAKE) as tc:
        first = wait_ready(tc)["details"]["worker"]["pid"]
        job = wait_job(tc, tc.post("/v1/mesh/jobs", json={"image": png()}).json()["id"])
        assert job["status"] == "failed" and job["error"]["code"] == "out_of_memory", job
        message = job["error"]["message"]
        assert "ran out of GPU memory" in message and "detail 512" in message and "GB of the 24 GB card" in message
        deadline = time.time() + 20
        while time.time() < deadline:  # the worker leaves and CORE starts a fresh one, without calling it a crash
            d = tc.get("/v1/services/mesh").json()
            if d["health"] == "ok" and d["details"]["worker"]["pid"] not in (None, first):
                break
            time.sleep(0.1)
        w = d["details"]["worker"]
        assert d["health"] == "ok" and w["fresh_starts_after_gpu_errors"] == 1 and w["restarts"] == 0, d


def test_windows_out_of_memory_is_named_even_under_trellis_retry():
    """TRELLIS.2 retries a failed model load under another name, so a 404 can hide "paging file is too small"."""
    from clef_server.mesh.worker import friendly_error

    class RepositoryNotFoundError(OSError):
        pass

    try:
        try:
            raise OSError("The paging file is too small for this operation to complete. (os error 1455)")
        except OSError:
            raise RepositoryNotFoundError("404 Client Error. Repository Not Found for url: https://huggingface.co/ckpts/x/"
                                          "resolve/main/.json. If you are trying to access a private or gated repo, ...")
    except OSError as exc:
        message = friendly_error(exc)
    assert "Windows ran out of memory" in message and "page file" in message and "gated" not in message

    plain = RepositoryNotFoundError("404 Client Error. Repository Not Found. If you are trying to access a private or gated repo")
    assert "access to" not in friendly_error(plain)  # a real 404 isn't reported as a missing licence
