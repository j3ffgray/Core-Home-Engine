"""Flows: planning, the runner, the API and the client, over small fake services that speak the job contract.

The fakes (tests/fake_services) sit behind the real ServiceManager, FlowManager and routes, so a flow reaches
them exactly as it reaches real services: through CoreClient and /v1/<service>/jobs.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
import time
from pathlib import Path

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from chs_server.flows.animate_character.flow import AnimateCharacter, AnimateRequest, glb_has_skin
from chs_server.flows.base import PlanError
from tests.fake_services import Spec, build_app, default_specs, tiny_glb

LOCAL = ("127.0.0.1", 50000)
FLOW = "animate-character"


@pytest.fixture(autouse=True)
def _env():
    saved = dict(os.environ)
    os.environ.update({"CHS_MOCK": "true", "CHS_API_KEY": "", "CHS_ADMIN_KEY": "",
                       "CHS_DATA_DIR": tempfile.mkdtemp(prefix="chs-flows-test-")})
    for k in list(os.environ):
        if k.startswith("CHS_FLOWS_") or k.startswith("CHS_ANIMATE_"):
            del os.environ[k]
    from chs_server.config import get_settings

    get_settings.cache_clear()
    yield
    os.environ.clear()
    os.environ.update(saved)
    get_settings.cache_clear()


def client(specs=None, **kw) -> TestClient:
    return TestClient(build_app(specs, **kw), client=LOCAL)


def b64glb(skinned=False) -> str:
    return "data:model/gltf-binary;base64," + base64.b64encode(tiny_glb(skinned)).decode()


def wait_run(tc, run_id, timeout=15.0, until=("done", "failed", "cancelled")) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = tc.get(f"/v1/flows/{FLOW}/runs/{run_id}").json()
        if run["status"] in until:
            return run
        time.sleep(0.03)
    raise AssertionError(f"run {run_id} didn't finish: {run}")


def wait_step(tc, run_id, step, status, timeout=10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = tc.get(f"/v1/flows/{FLOW}/runs/{run_id}").json()
        st = {s["name"]: s for s in run["steps"]}[step]
        if st["status"] == status:
            return run
        time.sleep(0.02)
    raise AssertionError(f"{step} never became {status}: {run}")


def steps_of(run) -> dict:
    return {s["name"]: s for s in run["steps"]}


def engine(tc, service):
    return getattr(tc.app.state, service)


PROMPT_TEXT = {"character": {"prompt": "a knight in armour"}, "motion": {"text": "walks forward and waves"}}


# ---------------------------------------------------------------------------- plan (pure)


def plan(data):
    flow = AnimateCharacter(None)
    steps = flow.checked_plan(AnimateRequest.model_validate(data))
    return {s.name: sorted(s.after) for s in steps}, steps


CHARACTERS = {
    "prompt": ({"prompt": "a robot"}, ["mesh", "rig", "bonemap"]),
    "image": ({"image": "data:image/png;base64,AAAA"}, ["mesh", "rig", "bonemap"]),
    "prompt+image": ({"prompt": "make it red", "image": "data:image/png;base64,AAAA"}, ["mesh", "rig", "bonemap"]),
    "glb": ({"glb": b64glb(False)}, ["rig", "bonemap"]),
    "glb-rigged": ({"glb": b64glb(True)}, ["bonemap"]),
    "uri": ({"uri": "core://mesh/jobs/abc/model.glb"}, ["rig", "bonemap"]),
    "uri-rigged": ({"uri": "core://rig/jobs/abc/rigged.glb"}, ["bonemap"]),
    "uri-hint": ({"uri": "https://example.com/hero.glb", "rigged": True}, ["bonemap"]),
}
MOTIONS = {
    "text": ({"text": "jumps"}, ["kimodo"]),
    "text-kimodo": ({"text": "jumps", "generator": "kimodo"}, ["kimodo"]),
    "text-both": ({"text": ["jumps", "lands"], "generator": "kimodo+motionbricks"}, ["kimodo", "motionbricks"]),
    "keys": ({"keys": "core://kimodo/jobs/k1/keys.json"}, ["motionbricks"]),
    "keys-inline": ({"keys": {"keys": [{"t": 0}]}, "generator": "motionbricks"}, ["motionbricks"]),
    "timeline": ({"timeline": [{"clip": "walk", "s": 2}]}, ["motionbricks"]),
    "primitives": ({"primitives": [{"type": "jump"}]}, ["motionbricks"]),
}


@pytest.mark.parametrize("cname", list(CHARACTERS))
@pytest.mark.parametrize("mname", list(MOTIONS))
def test_plan_matrix(cname, mname):
    character, char_steps = CHARACTERS[cname]
    motion, motion_steps = MOTIONS[mname]
    deps, steps = plan({"character": character, "motion": motion})
    assert list(deps) == [*char_steps, *motion_steps, "retarget"]
    # the character branch is a chain; bonemap waits for the last character step
    if "rig" in deps:
        assert deps["rig"] == (["mesh"] if "mesh" in deps else [])
        assert deps["bonemap"] == ["rig"]
    elif "mesh" not in deps:
        assert deps["bonemap"] == []
    if "motionbricks" in deps:
        assert deps["motionbricks"] == (["kimodo"] if "kimodo" in deps else [])
    assert deps["retarget"] == sorted(["bonemap", motion_steps[-1]])
    # the motion branch never waits on the character branch
    for name in motion_steps:
        assert not set(deps[name]) & set(char_steps)
    byname = {s.name: s for s in steps}
    assert byname["retarget"].final["animated.glb"] == "animated.glb"


def test_plan_requests_built():
    flow = AnimateCharacter(None)
    req = AnimateRequest.model_validate({"character": {"prompt": "a knight.", "mesh": {"resolution": "512"}},
                                         "motion": {"text": "waves", "generator": "kimodo+motionbricks", "seed": 3},
                                         "output": {"clip_name": "wave", "fps": 24, "root_motion": False}})
    steps = {s.name: s for s in flow.checked_plan(req)}
    mesh = steps["mesh"].build(None)
    assert mesh == {"prompt": "a knight, standing in a T-pose, arms out", "resolution": "512"}
    kimodo = steps["kimodo"].build(None)
    assert kimodo["prompts"] == "waves" and kimodo["extract_keys"] == "auto" and kimodo["seed"] == 3
    # image only: straight through, no hint; a prompt that already asks for a T-pose isn't changed
    req = AnimateRequest.model_validate({"character": {"image": "data:image/png;base64,AAAA"}, "motion": {"text": "x"}})
    assert flow.checked_plan(req)[0].build(None) == {"image": "data:image/png;base64,AAAA"}
    req = AnimateRequest.model_validate({"character": {"prompt": "a robot in a T-pose"}, "motion": {"text": "x"}})
    assert flow.checked_plan(req)[0].build(None)["prompt"] == "a robot in a T-pose"
    # kimodo alone: no key extraction
    req = AnimateRequest.model_validate({"character": {"prompt": "a"}, "motion": {"text": "x"}})
    assert {s.name: s for s in flow.checked_plan(req)}["kimodo"].build(None)["extract_keys"] is None


def test_plan_tpose_hint_setting():
    os.environ["CHS_ANIMATE_TPOSE_HINT"] = ", arms wide"
    from chs_server.flows.animate_character.settings import AnimateSettings

    flow = AnimateCharacter(AnimateSettings())
    req = AnimateRequest.model_validate({"character": {"prompt": "an elf"}, "motion": {"text": "x"}})
    assert flow.checked_plan(req)[0].build(None)["prompt"] == "an elf, arms wide"


@pytest.mark.parametrize("motion,message", [
    ({"generator": "kimodo"}, "needs motion.text"),
    ({"text": "x", "generator": "motionbricks"}, "MotionBricks alone"),
    ({}, "MotionBricks alone"),
    ({"text": "x", "timeline": [1]}, "use the motionbricks generator"),
    ({"text": "x", "keys": "core://a/jobs/b/keys.json", "generator": "kimodo+motionbricks"}, "come from Kimodo"),
    ({"timeline": [1], "primitives": [2]}, "not timeline and primitives"),
])
def test_plan_errors(motion, message):
    with pytest.raises(PlanError, match=message):
        plan({"character": {"prompt": "a"}, "motion": motion})


def test_request_validation():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="one way"):
        AnimateRequest.model_validate({"character": {"prompt": "a", "glb": b64glb()}, "motion": {"text": "x"}})
    with pytest.raises(ValidationError, match="as a prompt"):
        AnimateRequest.model_validate({"character": {}, "motion": {"text": "x"}})


def test_glb_skin_detection():
    assert glb_has_skin(b64glb(True)) and not glb_has_skin(b64glb(False))
    assert glb_has_skin(base64.b64encode(tiny_glb(True)).decode())
    assert not glb_has_skin("not base64 at all!") and not glb_has_skin("")


# ---------------------------------------------------------------------------- the runner


def test_full_run_branches_meet_at_retarget():
    specs = default_specs()
    specs["mesh"].delay = 0.4
    specs["kimodo"].delay = 0.4
    with client(specs) as tc:
        r = tc.post(f"/v1/flows/{FLOW}/runs", json={**PROMPT_TEXT, "motion": {"text": "waves",
                                                                            "generator": "kimodo+motionbricks"}})
        assert r.status_code == 202, r.text
        run = wait_run(tc, r.json()["id"])
        assert run["status"] == "done", run
        st = steps_of(run)
        assert [s["name"] for s in run["steps"]] == ["mesh", "rig", "bonemap", "kimodo", "motionbricks", "retarget"]
        assert all(s["status"] == "done" and s["job_id"] for s in run["steps"])
        mesh, kimodo, retarget = engine(tc, "mesh"), engine(tc, "kimodo"), engine(tc, "retarget")
        # the two branches overlapped: kimodo started before the mesh finished
        t = lambda e, ev: next(x[2] for x in e.timeline if x[1] == ev)
        assert t(kimodo, "start") < t(mesh, "end")
        assert t(retarget, "start") >= max(t(engine(tc, "bonemap"), "end"), t(engine(tc, "motionbricks"), "end"))
        # what each service got
        assert mesh.submitted[0]["prompt"].endswith(", standing in a T-pose, arms out")
        assert engine(tc, "rig").submitted[0] == {"mesh_job": st["mesh"]["job_id"]}
        assert engine(tc, "bonemap").submitted[0] == {"glb": f"core://rig/jobs/{st['rig']['job_id']}/rigged.glb",
                                                      "rig_json": f"core://rig/jobs/{st['rig']['job_id']}/rig.json"}
        assert engine(tc, "motionbricks").submitted[0] == {
            "mode": "keys", "keys": f"core://kimodo/jobs/{st['kimodo']['job_id']}/keys.json"}
        assert retarget.submitted[0] == {
            "glb": f"core://rig/jobs/{st['rig']['job_id']}/rigged.glb",
            "bonemap": f"core://bonemap/jobs/{st['bonemap']['job_id']}/bonemap.json",
            "motion": f"core://motionbricks/jobs/{st['motionbricks']['job_id']}/motion.npz",
            "clip_name": "animation", "fps": 30, "root_motion": True}
        # legacy services get uris filled in by the client
        assert st["mesh"]["uris"]["model.glb"] == f"core://mesh/jobs/{st['mesh']['job_id']}/model.glb"
        # final files copied into the run folder
        assert set(run["urls"]) == {"animated.glb", "report.json"}
        glb = tc.get(run["urls"]["animated.glb"])
        assert glb.status_code == 200 and glb.headers["content-type"] == "model/gltf-binary"
        assert glb.content == tiny_glb(True)
        folder = Path(os.environ["CHS_DATA_DIR"]) / "flows" / FLOW / run["id"]
        assert (folder / "animated.glb").is_file() and json.loads((folder / "run.json").read_text())["status"] == "done"
        assert tc.get(f"/v1/flows/{FLOW}/runs/{run['id']}/nope.bin").status_code == 404
        for bad in ("..%2Frun.json", "..%2F..%2Fflows.json", "%2E%2E"):
            assert tc.get(f"/v1/flows/{FLOW}/runs/{run['id']}/{bad}").status_code == 404


def test_rigged_glb_upload_is_a_run_file_sent_once():
    with client() as tc:
        r = tc.post(f"/v1/flows/{FLOW}/runs", json={"character": {"glb": b64glb(True)}, "motion": {"text": "x"}})
        run = wait_run(tc, r.json()["id"])
        st = steps_of(run)
        assert run["status"] == "done" and [s["name"] for s in run["steps"]] == ["bonemap", "kimodo", "retarget"]
        assert engine(tc, "mesh").submitted == [] and engine(tc, "rig").submitted == []
        # kept in the run's folder, referenced as run://; no base64 in run.json or in any job's params
        folder = Path(os.environ["CHS_DATA_DIR"]) / "flows" / FLOW / run["id"]
        assert (folder / "uploads" / "glb.glb").read_bytes() == tiny_glb(True)
        saved = (folder / "run.json").read_text()
        assert "base64" not in saved and run["request"]["character"]["glb"] == "run://glb.glb"
        assert run["request"]["character"]["rigged"] is True
        # sent once, as a file, to the first service; the next step uses that service's copy
        assert engine(tc, "bonemap").uploads[0]["glb"] == tiny_glb(True)
        assert engine(tc, "bonemap").submitted[0]["glb"] is None
        assert engine(tc, "retarget").submitted[0]["glb"] == f"core://bonemap/jobs/{st['bonemap']['job_id']}/in/glb.glb"
        assert engine(tc, "retarget").uploads[0] == {}
        assert all("base64" not in json.dumps(e.submitted) for e in (engine(tc, "bonemap"), engine(tc, "retarget")))


def test_skinned_data_uri_skips_rig():
    with client() as tc:
        p = tc.post(f"/v1/flows/{FLOW}/plan", json={"character": {"uri": b64glb(True)}, "motion": {"text": "x"}}).json()
        assert [s["name"] for s in p["steps"]] == ["bonemap", "kimodo", "retarget"]
        p = tc.post(f"/v1/flows/{FLOW}/plan", json={"character": {"uri": b64glb(False)}, "motion": {"text": "x"}}).json()
        assert [s["name"] for s in p["steps"]][0] == "rig"


def test_form_upload_and_uri_inputs():
    with client() as tc:
        r = tc.post(f"/v1/flows/{FLOW}/runs/form",
                    data={"request": json.dumps({"motion": {"text": "spins"}})},
                    files={"glb": ("hero.glb", tiny_glb(False), "model/gltf-binary")})
        assert r.status_code == 202, r.text
        run = wait_run(tc, r.json()["id"])
        assert run["status"] == "done" and steps_of(run)["rig"]["status"] == "done"
        assert run["request"]["character"]["glb"] == "run://glb.glb"
        assert base64.b64decode(engine(tc, "rig").submitted[0]["glb"]) == tiny_glb(False)  # the rig service: inline
        assert tc.post(f"/v1/flows/{FLOW}/runs/form", data={"request": "{}"},
                       files={"other": ("x", b"x", "text/plain")}).status_code == 400
        # a GLB from another service's job: fetched through the API and sent to the rig service
        bonemap_job = steps_of(run)["bonemap"]["job_id"]
        engine(tc, "bonemap").data[bonemap_job]["model.glb"] = tiny_glb(False)
        engine(tc, "bonemap").jobs[bonemap_job]["files"].append("model.glb")
        r = tc.post(f"/v1/flows/{FLOW}/runs", json={"character": {"uri": f"core://bonemap/jobs/{bonemap_job}/model.glb"},
                                                   "motion": {"text": "x"}})
        run = wait_run(tc, r.json()["id"])
        assert run["status"] == "done", run
        sent = engine(tc, "rig").submitted[-1]
        assert base64.b64decode(sent["glb"]) == tiny_glb(False) and sent["name"] == "model.glb"


def test_not_humanoid_cancels_the_motion_branch():
    specs = default_specs()
    specs["bonemap"].fail = lambda p, n: {"code": "not_humanoid", "message": "four legs"}
    specs["kimodo"].delay = 3.0
    with client(specs) as tc:
        r = tc.post(f"/v1/flows/{FLOW}/runs", json={**PROMPT_TEXT, "motion": {"text": "x", "generator": "kimodo+motionbricks"}})
        run = wait_run(tc, r.json()["id"])
        st = steps_of(run)
        assert run["status"] == "failed" and run["error"]["code"] == "not_humanoid" and run["error"]["step"] == "bonemap"
        assert st["bonemap"]["status"] == "failed"
        assert st["kimodo"]["status"] == "cancelled" and st["motionbricks"]["status"] == "cancelled"
        assert st["retarget"]["status"] in ("skipped", "cancelled")
        kimodo_job = engine(tc, "kimodo").jobs[st["kimodo"]["job_id"]]
        assert kimodo_job["status"] == "cancelled"  # the child job was cancelled too
        assert engine(tc, "retarget").submitted == []


def test_motion_failure_keeps_character_branch_then_resume():
    specs = default_specs()
    specs["kimodo"].fail = lambda p, n: {"code": "bad_prompt", "message": "nope"} if n == 1 else None
    with client(specs) as tc:
        r = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT)
        run_id = r.json()["id"]
        run = wait_run(tc, run_id)
        st = steps_of(run)
        assert run["status"] == "failed" and run["error"]["code"] == "bad_prompt"
        assert st["rig"]["status"] == "done" and st["bonemap"]["status"] == "done"
        assert st["retarget"]["status"] == "skipped"
        mesh_job = st["mesh"]["job_id"]
        assert tc.post(f"/v1/flows/{FLOW}/runs/{run_id}/rerun?from=nope").status_code == 400
        r = tc.post(f"/v1/flows/{FLOW}/runs/{run_id}/resume")
        assert r.status_code == 202, r.text
        run = wait_run(tc, run_id)
        assert run["status"] == "done", run
        assert steps_of(run)["mesh"]["job_id"] == mesh_job and len(engine(tc, "mesh").submitted) == 1
        assert len(engine(tc, "kimodo").submitted) == 2 and run["executions"] == 2
        assert tc.post(f"/v1/flows/{FLOW}/runs/{run_id}/resume").status_code == 409  # done: nothing to resume


def test_rerun_from_a_step_redoes_it_and_what_follows():
    with client() as tc:
        run_id = tc.post(f"/v1/flows/{FLOW}/runs", json={**PROMPT_TEXT, "motion": {
            "text": "x", "generator": "kimodo+motionbricks"}}).json()["id"]
        first = steps_of(wait_run(tc, run_id))
        r = tc.post(f"/v1/flows/{FLOW}/runs/{run_id}/rerun", params={"from": "motionbricks"})
        assert r.status_code == 202
        run = wait_run(tc, run_id)
        again = steps_of(run)
        assert run["status"] == "done"
        for name in ("mesh", "rig", "bonemap", "kimodo"):
            assert again[name]["job_id"] == first[name]["job_id"]
        for name in ("motionbricks", "retarget"):
            assert again[name]["job_id"] != first[name]["job_id"]
            assert again[name]["jobs"] == [first[name]["job_id"], again[name]["job_id"]]
        assert len(engine(tc, "kimodo").submitted) == 1 and len(engine(tc, "retarget").submitted) == 2


def test_retry_once_when_the_worker_was_recycled():
    specs = default_specs()
    specs["kimodo"].fail = lambda p, n: {"code": "worker_recycled", "message": "recycled"} if n <= 1 else None
    specs["bonemap"].fail = lambda p, n: {"code": "worker_recycled", "message": "recycled"}  # every time
    with client(specs) as tc:
        run = wait_run(tc, tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"])
        st = steps_of(run)
        assert st["kimodo"]["status"] == "done" and st["kimodo"]["attempt"] == 2 and len(st["kimodo"]["jobs"]) == 2
        assert st["bonemap"]["status"] == "failed" and st["bonemap"]["attempt"] == 2  # only once more
        assert len(engine(tc, "bonemap").submitted) == 2


def test_retry_after_503_while_restarting_but_not_when_off():
    specs = default_specs()
    specs["kimodo"].reject = lambda p, n: (503, {"code": "service_restarting", "message": "restarting"}) if n == 1 else None
    with client(specs) as tc:
        run = wait_run(tc, tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"])
        assert run["status"] == "done" and steps_of(run)["kimodo"]["attempt"] == 2
    specs = default_specs()
    specs["kimodo"].reject = lambda p, n: (503, {"code": "service_stopped", "message": "off"})
    with client(specs) as tc:
        run = wait_run(tc, tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"])
        st = steps_of(run)
        # the service reports running, so one retry happens; the second refusal fails the step
        assert st["kimodo"]["status"] == "failed" and st["kimodo"]["error"]["code"] == "service_stopped"
        assert st["kimodo"]["attempt"] == 2


def test_cancel_a_run_cancels_its_jobs():
    specs = default_specs()
    specs["mesh"].delay = 5.0
    specs["kimodo"].delay = 5.0
    with client(specs) as tc:
        run_id = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"]
        wait_step(tc, run_id, "mesh", "running")
        wait_step(tc, run_id, "kimodo", "running")
        r = tc.post(f"/v1/flows/{FLOW}/runs/{run_id}/cancel")
        assert r.status_code == 200
        run = wait_run(tc, run_id)
        st = steps_of(run)
        assert run["status"] == "cancelled"
        assert st["mesh"]["status"] == "cancelled" and st["kimodo"]["status"] == "cancelled"
        assert st["rig"]["status"] == "cancelled"
        assert engine(tc, "mesh").jobs[st["mesh"]["job_id"]]["status"] == "cancelled"
        assert engine(tc, "kimodo").jobs[st["kimodo"]["job_id"]]["status"] == "cancelled"
        # and it can be resumed
        specs["mesh"].delay = specs["kimodo"].delay = 0.05
        assert tc.post(f"/v1/flows/{FLOW}/runs/{run_id}/resume").status_code == 202
        assert wait_run(tc, run_id)["status"] == "done"


def test_wrong_reference_fails_the_step():
    """The fakes resolve core:// inputs; a step that passes a bad one fails like it would for real."""
    specs = default_specs()
    specs["retarget"].inputs = ("glb", "bonemap", "motion", "missing")
    with client(specs) as tc:
        run = wait_run(tc, tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"])
        assert run["status"] == "done"
    specs = default_specs()
    specs["kimodo"].files = {"motion.npz": b"x"}  # no keys.json for MotionBricks
    with client(specs) as tc:
        run = wait_run(tc, tc.post(f"/v1/flows/{FLOW}/runs", json={**PROMPT_TEXT, "motion": {
            "text": "x", "generator": "kimodo+motionbricks"}}).json()["id"])
        assert run["status"] == "failed" and run["error"]["code"] == "input_not_found"
        assert run["error"]["step"] == "motionbricks"


# ---------------------------------------------------------------------------- the API


def test_list_blocked_plan_and_auto_start():
    with client(disabled=("bonemap",)) as tc:
        flows = tc.get("/v1/flows").json()["flows"]
        f = next(x for x in flows if x["id"] == FLOW)
        assert f["state"] == "blocked" and f["blocked_by"] == ["bonemap"] and f["health"] == "warn"
        assert f["requires"] == ["bonemap", "retarget"] and f["ui"] == f"/flows/{FLOW}/app"
        # dry run
        p = tc.post(f"/v1/flows/{FLOW}/plan", json=PROMPT_TEXT).json()
        assert [s["name"] for s in p["steps"]] == ["mesh", "rig", "bonemap", "kimodo", "retarget"]
        assert p["off"] == ["bonemap"] and p["runnable"] is False
        assert set(p["services"]) == {"mesh", "rig", "bonemap", "kimodo", "retarget"}
        assert tc.post(f"/v1/flows/{FLOW}/plan", json={"character": {}, "motion": {}}).status_code == 400
        assert tc.post(f"/v1/flows/{FLOW}/plan", json={**PROMPT_TEXT, "motion": {"generator": "kimodo"}}).status_code == 400
        # refused while blocked
        r = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT)
        assert r.status_code == 503 and r.json()["error"]["code"] == "flow_blocked"
        assert r.json()["error"]["services"] == ["bonemap"] and "bonemap" in r.json()["error"]["message"]
        # an optional service that the plan needs blocks too
        tc.post("/v1/services/kimodo/stop?wait=true")
        r = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT)
        assert r.json()["error"]["services"] == ["bonemap", "kimodo"]
        # auto_start from the LAN (not admin: no admin key, not this PC) is refused
        lan = TestClient(tc.app, client=("10.0.0.5", 1))
        r = lan.post(f"/v1/flows/{FLOW}/runs", json={**PROMPT_TEXT, "auto_start": True})
        assert r.status_code == 403 and r.json()["error"]["code"] == "admin_required"
        # from this PC (admin) auto_start switches them on
        r = tc.post(f"/v1/flows/{FLOW}/runs", json={**PROMPT_TEXT, "auto_start": True})
        assert r.status_code == 202, r.text
        run = wait_run(tc, r.json()["id"])
        assert run["status"] == "done" and sorted(run["services_started"]) == ["bonemap", "kimodo"]
        assert tc.get("/v1/services/bonemap").json()["state"] == "running"
        assert next(x for x in tc.get("/v1/flows").json()["flows"] if x["id"] == FLOW)["state"] == "ready"


def test_auto_start_setting_and_query():
    os.environ["CHS_FLOWS_AUTO_START"] = "true"
    with client(disabled=("retarget",)) as tc:
        run = wait_run(tc, tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"])
        assert run["status"] == "done" and run["services_started"] == ["retarget"]
    del os.environ["CHS_FLOWS_AUTO_START"]
    with client(disabled=("retarget",)) as tc:
        r = tc.post(f"/v1/flows/{FLOW}/runs?auto_start=true", json=PROMPT_TEXT)
        assert r.status_code == 202 and wait_run(tc, r.json()["id"])["status"] == "done"


def test_missing_service_blocks_even_with_auto_start():
    specs = default_specs()
    del specs["retarget"]
    with client(specs) as tc:
        f = tc.get(f"/v1/flows/{FLOW}").json()
        assert f["state"] == "blocked" and "not installed" in f["summary"]
        r = tc.post(f"/v1/flows/{FLOW}/runs", json={**PROMPT_TEXT, "auto_start": True})
        assert r.status_code == 503 and r.json()["error"]["not_installed"] == ["retarget"]


def test_switch_persists_in_flows_json():
    with client() as tc:
        assert tc.get(f"/v1/flows/{FLOW}").json()["enabled"] is True
        r = tc.post(f"/v1/flows/{FLOW}/stop")
        assert r.status_code == 200 and r.json()["state"] == "off"
        r = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT)
        assert r.status_code == 503 and r.json()["error"]["code"] == "flow_stopped"
    saved = json.loads((Path(os.environ["CHS_DATA_DIR"]) / "flows.json").read_text())
    assert saved["flows"][FLOW]["enabled"] is False
    with client() as tc:
        assert tc.get(f"/v1/flows/{FLOW}").json()["enabled"] is False
        tc.post(f"/v1/flows/{FLOW}/start")
        assert tc.get(f"/v1/flows/{FLOW}").json()["state"] == "ready"
    assert json.loads((Path(os.environ["CHS_DATA_DIR"]) / "flows.json").read_text())["flows"][FLOW]["enabled"] is True
    assert TestClient(build_app(), client=("10.0.0.5", 1)).__enter__().post(f"/v1/flows/{FLOW}/stop").status_code == 403


def test_runs_survive_a_restart_and_are_listed():
    specs = default_specs()
    specs["kimodo"].delay = 30.0
    with client(specs) as tc:
        done_id = None
        run_id = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"]
        wait_step(tc, run_id, "kimodo", "running")
    with client() as tc:
        run = tc.get(f"/v1/flows/{FLOW}/runs/{run_id}").json()
        assert run["status"] == "failed" and run["error"]["code"] in ("server_stopped", "server_restarted")
        listed = tc.get(f"/v1/flows/{FLOW}/runs").json()["runs"]
        assert listed[0]["id"] == run_id
        assert tc.post(f"/v1/flows/{FLOW}/runs/{run_id}/resume").status_code == 202
        assert wait_run(tc, run_id)["status"] == "done"
        assert tc.get(f"/v1/flows/{FLOW}/runs/{run_id}/run.json").status_code == 200
        assert tc.delete(f"/v1/flows/{FLOW}/runs/{run_id}").status_code == 200
        assert tc.get(f"/v1/flows/{FLOW}/runs/{run_id}").status_code == 404
        del done_id


def test_keep_runs_prunes_old_runs():
    os.environ["CHS_FLOWS_KEEP_RUNS"] = "2"
    with client() as tc:
        ids = []
        for _ in range(3):
            ids.append(tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"])
            wait_run(tc, ids[-1])
        tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT)
        listed = [r["id"] for r in tc.get(f"/v1/flows/{FLOW}/runs").json()["runs"]]
        assert ids[0] not in listed and len(listed) <= 3


def test_schema_page_and_unknown_flow():
    with client() as tc:
        s = tc.get(f"/v1/flows/{FLOW}/schema").json()
        assert s["request"]["properties"]["character"] and s["files"]["glb"] == "character.glb"
        page = tc.get(f"/flows/{FLOW}/app")
        assert page.status_code == 200 and "text/html" in page.headers["content-type"] and "/ws" in page.text
        assert tc.get("/flows/nope/app", follow_redirects=False).status_code in (302, 307)
        assert tc.get("/v1/flows/nope").status_code == 404
        assert tc.post("/v1/flows/nope/runs", json={}).status_code == 404
        assert tc.get(f"/v1/flows/{FLOW}/logs").status_code == 200


def test_websocket_starts_and_streams_a_run():
    with client() as tc:
        with tc.websocket_connect(f"/v1/flows/{FLOW}/ws") as ws:
            hello = ws.receive_json()
            assert hello["event"] == "hello" and hello["flow"]["id"] == FLOW
            ws.send_json({"op": "start", "request": PROMPT_TEXT, "ref": 7})
            accepted = ws.receive_json()
            while accepted["event"] != "accepted":
                accepted = ws.receive_json()
            assert accepted["ref"] == 7
            run_id = accepted["run"]["id"]
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["event"] == "run" and ev["status"] in ("done", "failed", "cancelled"):
                    break
            assert ev["status"] == "done" and "animated.glb" in ev["urls"]
            steps = [e for e in events if e["event"] == "step"]
            assert {e["step"] for e in steps} == {"mesh", "rig", "bonemap", "kimodo", "retarget"}
            assert any(e.get("child", {}).get("event") == "progress" for e in steps)
            assert all(e["run"] == run_id for e in events)
            ws.send_json({"op": "rerun", "run": run_id, "from": "nope", "ref": 8})
            err = ws.receive_json()
            assert err["event"] == "error" and err["ref"] == 8
            ws.send_json({"op": "ping"})
            assert ws.receive_json()["event"] == "pong"
            ws.send_json({"op": "start", "request": {"character": {}}, "ref": 9})
            assert ws.receive_json()["error"]["code"] == "invalid_request"


def test_api_key_auto_start_needs_admin(monkeypatch):
    os.environ["CHS_API_KEY"] = "secret"
    os.environ["CHS_ADMIN_KEY"] = "admin-secret"
    from chs_server.config import get_settings
    from chs_server.flows.manager import FlowManager

    get_settings.cache_clear()
    # Until chs_server.auth accepts the internal token, the in-process client needs the API key (test-only path).
    monkeypatch.setattr(FlowManager, "send_api_key_in_process", True)
    with client(disabled=("retarget",)) as tc:
        assert tc.get("/v1/flows").status_code == 401
        h = {"X-API-Key": "secret"}
        # blocked, no auto_start: 503 naming the service; auto_start by a non-admin: 403
        r = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT, headers=h)
        assert r.status_code == 503 and r.json()["error"]["services"] == ["retarget"]
        r = tc.post(f"/v1/flows/{FLOW}/runs", json={**PROMPT_TEXT, "auto_start": True}, headers=h)
        assert r.status_code == 403 and r.json()["error"]["code"] == "admin_required"
        assert tc.post(f"/v1/flows/{FLOW}/runs?auto_start=true", json=PROMPT_TEXT, headers=h).status_code == 403
        with tc.websocket_connect(f"/v1/flows/{FLOW}/ws?api_key=secret") as ws:
            ws.receive_json()
            ws.send_json({"op": "start", "request": {**PROMPT_TEXT, "auto_start": True}, "ref": 1})
            assert ws.receive_json()["error"]["code"] == "admin_required"
        assert tc.get("/v1/services/retarget", headers=h).json()["state"] == "stopped"
        # an admin may: the manager switches the service on itself
        r = tc.post(f"/v1/flows/{FLOW}/runs", json={**PROMPT_TEXT, "auto_start": True},
                    headers={**h, "X-Admin-Key": "admin-secret"})
        assert r.status_code == 202, r.text
        run = wait_run_h(tc, r.json()["id"], h)
        assert run["status"] == "done" and run["services_started"] == ["retarget"], run
        assert tc.post(f"/v1/flows/{FLOW}/stop", headers=h).status_code == 403
        assert tc.post(f"/v1/flows/{FLOW}/stop", headers={**h, "X-Admin-Key": "admin-secret"}).status_code == 200


def wait_run_h(tc, run_id, headers, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = tc.get(f"/v1/flows/{FLOW}/runs/{run_id}", headers=headers).json()
        if run["status"] in ("done", "failed", "cancelled"):
            return run
        time.sleep(0.03)
    raise AssertionError(run)


# ---------------------------------------------------------------------------- CoreClient


def test_core_client_in_process():
    from chs_server.flows.client import CoreClient, JobFailed

    specs = default_specs()
    specs["bonemap"].fail = lambda p, n: {"code": "not_humanoid", "message": "a teapot"} if n == 2 else None
    app = build_app(specs)
    seen_scopes = []

    @app.get("/v1/test/scope")
    async def scope(request: Request):
        seen_scopes.append(request.scope.get("chs.internal"))
        return {}

    with TestClient(app, client=LOCAL) as tc:
        manager = app.state.flows

        async def go():
            c = CoreClient(app=app, internal_token=manager.internal_token)
            job = await c.submit("bonemap", {"glb": "data:model/gltf-binary;base64," + base64.b64encode(b"g").decode()})
            assert job["status"] == "queued" and job["uris"] == {}
            events = [e async for e in c.watch("bonemap", job["id"])]
            names = [e["event"] for e in events]
            assert names[-1] == "done" and "progress" in names
            assert events[-1]["uris"]["bonemap.json"] == f"core://bonemap/jobs/{job['id']}/bonemap.json"
            assert await c.fetch_uri(events[-1]["uris"]["bonemap.json"]) == b'{"bones": {}}'
            job2 = await c.submit("bonemap", {"glb": "data:model/gltf-binary;base64,AAAA"})
            with pytest.raises(JobFailed) as info:
                await c.wait("bonemap", job2["id"], timeout=5)
            assert info.value.code == "not_humanoid" and info.value.job["status"] == "failed"
            # legacy (mesh) jobs are polled; uris are filled in
            mesh = await c.submit("mesh", {"prompt": "a"})
            done = await c.wait("mesh", mesh["id"], timeout=5)
            assert done["uris"]["model.glb"] == f"core://mesh/jobs/{mesh['id']}/model.glb"
            assert (await c.fetch("mesh", mesh["id"], "model.glb"))[:4] == b"glTF"
            assert (await c.schema("kimodo"))["outputs"]
            assert {s["id"] for s in (await c.services())["services"]} >= {"mesh", "bonemap"}
            await c.http.get("/v1/test/scope")
            # a service that's off: 503 from its route
            await c.http.post("/v1/services/kimodo/stop", params={"wait": "true"})
            from chs_server.flows.client import CoreError

            with pytest.raises(CoreError) as info:
                await c.submit("kimodo", {"prompts": "x"})
            assert info.value.status == 503 and info.value.code == "service_stopped"
            started = await c.start_service("kimodo")
            assert started["state"] == "running"
            cancelled = await c.submit("kimodo", {"prompts": "x"})
            await c.cancel("kimodo", cancelled["id"])
            with pytest.raises(JobFailed) as info:
                await c.wait("kimodo", cancelled["id"], timeout=5)
            assert info.value.code == "cancelled"
            await c.aclose()

        tc.portal.call(go)
    assert seen_scopes == [manager.internal_token]


def test_core_client_remote_over_http_and_websocket():
    """Against another CORE over the network: HTTP, and the services' sockets for events."""
    import socket
    import threading

    import uvicorn

    from chs_server.flows.client import CoreClient

    app = build_app()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    try:
        async def go():
            c = CoreClient(base_url=f"http://127.0.0.1:{port}")
            job = await c.submit("kimodo", {"prompts": "x"})
            events = [e async for e in c.watch("kimodo", job["id"])]
            assert events[-1]["event"] == "done" and "kimodo" not in c._no_ws
            mesh = await c.submit("mesh", {"prompt": "a"})
            done = await c.wait("mesh", mesh["id"], timeout=10)  # no socket: polled
            assert done["status"] == "done" and "mesh" in c._no_ws
            await c.aclose()

        asyncio.run(go())
        # flows against a remote CORE
        os.environ["CHS_FLOWS_REMOTE_CORE"] = f"http://127.0.0.1:{port}"
        local = build_app({})  # this CORE has no services of its own
        with TestClient(local, client=LOCAL) as tc:
            assert tc.get(f"/v1/flows/{FLOW}").json()["state"] == "ready"
            run = wait_run(tc, tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"])
            assert run["status"] == "done", run
            assert tc.get(run["urls"]["animated.glb"]).content == tiny_glb(True)
    finally:
        server.should_exit = True
        thread.join(10)


# ---------------------------------------------------------------------------- the real app


def test_real_app_serves_flows_and_console():
    os.environ.update({"CHS_AMARAN_ENABLED": "false", "CHS_HA_ENABLED": "false", "CHS_STORE_ENABLED": "false",
                       "CHS_CLEF_ENABLED": "false", "CHS_TRACK_ENABLED": "false", "CHS_IMAGE_ENABLED": "false",
                       "CHS_MESH_ENABLED": "false", "CHS_RIG_ENABLED": "false"})
    from chs_server.main import app

    with TestClient(app, client=LOCAL) as tc:
        flows = tc.get("/v1/flows").json()["flows"]
        f = next(x for x in flows if x["id"] == FLOW)
        installed = {s["id"] for s in tc.get("/v1/services").json()["services"]}
        assert f["enabled"] is True
        if not {"bonemap", "retarget"} <= installed:
            assert f["state"] == "blocked"
            r = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT)
            assert r.status_code == 503 and r.json()["error"]["code"] == "flow_blocked"
        assert tc.get(f"/flows/{FLOW}/app").status_code == 200
        page = tc.get("/").text
        assert 'id="navFlows"' in page and "/v1/flows" in page
        assert tc.post(f"/v1/flows/{FLOW}/plan", json=PROMPT_TEXT).json()["steps"][0]["name"] == "mesh"


# ---------------------------------------------------------------------------- services on the real job API


def _real_or_skip():
    pytest.importorskip("chs_server.jobs", reason="chs_server/jobs.py (the shared job API) isn't in this checkout")
    from tests.fake_services import build_mixed_app

    specs = default_specs()
    legacy = {k: specs[k] for k in ("mesh", "rig")}
    real = {k: specs[k] for k in ("bonemap", "kimodo", "motionbricks", "retarget")}
    return build_mixed_app, legacy, real


def test_full_run_over_the_real_job_api():
    build_mixed_app, legacy, real = _real_or_skip()
    with TestClient(build_mixed_app(legacy, real), client=LOCAL) as tc:
        r = tc.post(f"/v1/flows/{FLOW}/runs", json={**PROMPT_TEXT, "motion": {"text": "waves",
                                                                            "generator": "kimodo+motionbricks"}})
        run = wait_run(tc, r.json()["id"])
        assert run["status"] == "done", run
        st = steps_of(run)
        retarget = engine(tc, "retarget")
        job = retarget.get(st["retarget"]["job_id"])
        # every core:// input was fetched into the job's in/ folder, rig's legacy job dir included
        assert set(job.inputs) == {"glb", "bonemap", "motion"}
        assert job.params["glb"] == f"core://rig/jobs/{st['rig']['job_id']}/rigged.glb"
        assert (retarget.job_dir(job.id) / job.inputs["glb"]).read_bytes() == tiny_glb(True)
        assert st["kimodo"]["uris"]["keys.json"] == f"core://kimodo/jobs/{st['kimodo']['job_id']}/keys.json"
        assert tc.get(run["urls"]["animated.glb"]).content == tiny_glb(True)
        # every watch closed its subscription
        assert all(not engine(tc, sid).hub.subscribers for sid in real)


def test_upload_over_the_real_job_api_goes_as_files():
    build_mixed_app, legacy, real = _real_or_skip()
    with TestClient(build_mixed_app(legacy, real), client=LOCAL) as tc:
        r = tc.post(f"/v1/flows/{FLOW}/runs/form", data={"request": json.dumps({"motion": {"text": "x"}})},
                    files={"glb": ("hero.glb", tiny_glb(True), "model/gltf-binary")})
        run = wait_run(tc, r.json()["id"])
        assert run["status"] == "done", run
        st = steps_of(run)
        for sid in ("bonemap", "retarget"):
            job = engine(tc, sid).get(st[sid]["job_id"])
            assert "glb" in job.inputs and "base64" not in json.dumps(job.params)
            assert (engine(tc, sid).job_dir(job.id) / job.inputs["glb"]).read_bytes() == tiny_glb(True)


def test_not_humanoid_cancels_motion_over_the_real_job_api():
    build_mixed_app, legacy, real = _real_or_skip()
    real["bonemap"].fail = lambda p, n: {"code": "not_humanoid", "message": "a teapot"}
    real["kimodo"].delay = 5.0
    with TestClient(build_mixed_app(legacy, real), client=LOCAL) as tc:
        run = wait_run(tc, tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"])
        st = steps_of(run)
        assert run["error"]["code"] == "not_humanoid" and st["kimodo"]["status"] == "cancelled"
        deadline = time.time() + 5
        while engine(tc, "kimodo").get(st["kimodo"]["job_id"]).status != "cancelled" and time.time() < deadline:
            time.sleep(0.05)
        assert engine(tc, "kimodo").get(st["kimodo"]["job_id"]).status == "cancelled"


def test_core_client_over_the_real_job_api():
    build_mixed_app, legacy, real = _real_or_skip()
    from chs_server.flows.client import CoreClient, JobFailed

    real["kimodo"].fail = lambda p, n: {"code": "worker_restarted", "message": "recycled"} if p.get("boom") else None
    app = build_mixed_app(legacy, real)
    with TestClient(app, client=LOCAL) as tc:
        async def go():
            c = CoreClient(app=app, internal_token=app.state.flows.internal_token)
            job = await c.submit("kimodo", {"prompts": "x"})
            events = [e async for e in c.watch("kimodo", job["id"])]
            names = [e["event"] for e in events]
            assert names[-1] == "done" and "progress" in names and set(names) <= {
                "queued", "started", "stage", "progress", "done"}
            assert not engine(tc, "kimodo").hub.subscribers  # the subscription was closed
            bad = await c.submit("kimodo", {"prompts": "x", "boom": True})
            with pytest.raises(JobFailed) as info:
                await c.wait("kimodo", bad["id"], timeout=5)
            assert info.value.code == "worker_restarted"
            from chs_server.flows.client import CoreError

            with pytest.raises(CoreError) as info:  # inputs are fetched at submit: a bad reference fails at once
                await c.submit("bonemap", {"glb": "core://kimodo/jobs/nope/motion.npz"})
            assert info.value.status in (400, 404, 409)
            await c.aclose()

        tc.portal.call(go)


def test_remote_client_watches_the_real_job_socket():
    build_mixed_app, legacy, real = _real_or_skip()
    import socket
    import threading

    import uvicorn

    from chs_server.flows.client import CoreClient

    app = build_mixed_app(legacy, real)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    try:
        async def go():
            c = CoreClient(base_url=f"http://127.0.0.1:{port}", poll_interval=5.0)  # slow polling: events must come by socket
            job = await c.submit("kimodo", {"prompts": "x"})
            t0 = time.monotonic()
            events = [e async for e in c.watch("kimodo", job["id"])]
            assert events[-1]["event"] == "done" and events[-1]["uris"] and "kimodo" not in c._no_ws
            assert time.monotonic() - t0 < 4
            # an answer on the socket (no such job) doesn't turn the socket off for the service
            from chs_server.flows.client import CoreError

            with pytest.raises(CoreError) as info:
                await c.wait("kimodo", "nope00000000", timeout=10)
            assert info.value.status == 404 and "kimodo" not in c._no_ws
            await c.aclose()

        asyncio.run(go())
    finally:
        server.should_exit = True
        thread.join(10)


# ---------------------------------------------------------------------------- refinements


def test_in_process_client_sends_no_admin_key():
    os.environ["CHS_ADMIN_KEY"] = "admin-secret"
    from chs_server.config import get_settings
    from chs_server.flows.client import CoreClient

    get_settings.cache_clear()
    app = build_app()
    seen = []

    @app.get("/v1/test/headers")
    async def headers(request: Request):
        seen.append((dict(request.headers), request.scope.get("chs.internal")))
        return {}

    with TestClient(app, client=LOCAL) as tc:
        assert app.state.core_internal_token == app.state.flows.internal_token

        async def go():
            c = app.state.flows.client
            await c.http.get("/v1/test/headers")
            r = await c.http.post("/v1/flows/animate-character/stop")
            assert r.status_code == 403  # with an admin key set, the internal client isn't admin
            c2 = CoreClient(app=app, internal_token="t", admin_key="admin-secret")
            assert "x-admin-key" not in {k.lower() for k in c2.http.headers}
            await c2.aclose()

        tc.portal.call(go)
    hdrs, mark = seen[0]
    assert mark == app.state.core_internal_token
    assert "x-admin-key" not in hdrs and "x-api-key" not in hdrs


def test_retry_on_service_stopped_only_while_restarting():
    specs = default_specs()
    specs["kimodo"].delay = 1.0
    with client(specs) as tc:
        run_id = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"]
        wait_step(tc, run_id, "kimodo", "running")
        specs["kimodo"].delay = 0.05
        assert tc.post("/v1/services/kimodo/restart?wait=true").status_code == 200  # its job: service_stopped
        run = wait_run(tc, run_id)
        st = steps_of(run)
        assert run["status"] == "done", run
        assert st["kimodo"]["attempt"] == 2 and len(st["kimodo"]["jobs"]) == 2
    specs = default_specs()
    specs["kimodo"].delay = 2.0
    with client(specs) as tc:
        run_id = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"]
        wait_step(tc, run_id, "kimodo", "running")
        tc.post("/v1/services/kimodo/stop?wait=true")  # switched off: no retry
        run = wait_run(tc, run_id)
        st = steps_of(run)
        assert st["kimodo"]["status"] == "failed" and st["kimodo"]["attempt"] == 1, st["kimodo"]


def test_resume_redoes_a_reused_job_that_was_deleted():
    specs = default_specs()
    specs["kimodo"].fail = lambda p, n: {"code": "bad_prompt", "message": "no"} if n == 1 else None
    with client(specs) as tc:
        run_id = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"]
        first = steps_of(wait_run(tc, run_id))
        assert first["bonemap"]["status"] == "done"
        del engine(tc, "rig").jobs[first["rig"]["job_id"]]  # pruned by the rig service
        assert tc.post(f"/v1/flows/{FLOW}/runs/{run_id}/resume").status_code == 202
        run = wait_run(tc, run_id)
        again = steps_of(run)
        assert run["status"] == "done", run
        assert again["mesh"]["job_id"] == first["mesh"]["job_id"]  # still there: reused
        assert again["rig"]["job_id"] != first["rig"]["job_id"]  # gone: redone, and what follows it
        assert again["bonemap"]["job_id"] != first["bonemap"]["job_id"]


def test_step_timeout_cancels_its_job():
    os.environ["CHS_FLOWS_STEP_TIMEOUT_S"] = "0.5"
    specs = default_specs()
    specs["kimodo"].delay = 10.0
    with client(specs) as tc:
        run = wait_run(tc, tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).json()["id"])
        st = steps_of(run)
        assert st["kimodo"]["status"] == "failed" and st["kimodo"]["error"]["code"] == "timeout"
        assert engine(tc, "kimodo").jobs[st["kimodo"]["job_id"]]["status"] == "cancelled"


def test_max_active_runs():
    os.environ["CHS_FLOWS_MAX_ACTIVE"] = "1"
    specs = default_specs()
    specs["kimodo"].delay = 2.0
    with client(specs) as tc:
        first = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT)
        assert first.status_code == 202
        r = tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT)
        assert r.status_code == 429 and r.json()["error"]["code"] == "queue_full"
        tc.post(f"/v1/flows/{FLOW}/runs/{first.json()['id']}/cancel")
        assert tc.post(f"/v1/flows/{FLOW}/runs", json=PROMPT_TEXT).status_code == 202


@pytest.mark.parametrize("generator", ["kimodo", "kimodo+motionbricks"])
def test_end_to_end_over_the_real_services_in_mock_mode(generator):
    """A rigged humanoid GLB through the real bonemap, Kimodo, MotionBricks (mock workers) and retarget services."""
    needed = ["bonemap", "kimodo", "retarget"] + (["motionbricks"] if "motionbricks" in generator else [])
    for pkg in (f"chs_server.{n}.service" for n in needed):
        pytest.importorskip(pkg, reason=f"{pkg} isn't in this checkout yet")
    from tests.test_retarget import character_glb

    os.environ.update({"CHS_AMARAN_ENABLED": "false", "CHS_HA_ENABLED": "false", "CHS_STORE_ENABLED": "false",
                       "CHS_CLEF_ENABLED": "false", "CHS_TRACK_ENABLED": "false", "CHS_IMAGE_ENABLED": "false",
                       "CHS_MESH_ENABLED": "false", "CHS_RIG_ENABLED": "false", "CHS_KIMODO_ENABLED": "true",
                       "CHS_MOTIONBRICKS_ENABLED": "true",
                       "CHS_BONEMAP_ENABLED": "true", "CHS_RETARGET_ENABLED": "true"})
    from chs_server.main import app

    with TestClient(app, client=LOCAL) as tc:
        r = tc.post(f"/v1/flows/{FLOW}/runs/form",
                    data={"request": json.dumps({"motion": {"text": "A person walks forward.", "generator": generator},
                                                 "output": {"clip_name": "walk"}})},
                    files={"glb": ("hero.glb", character_glb(), "model/gltf-binary")})
        assert r.status_code == 202, r.text
        run = wait_run(tc, r.json()["id"], timeout=120)
        assert run["status"] == "done", run
        assert [s["name"] for s in run["steps"]] == ["bonemap", *needed[1:2], *needed[3:], "retarget"]
        glb = tc.get(run["urls"]["animated.glb"]).content
        assert glb[:4] == b"glTF" and b"walk" in glb
        assert json.loads(tc.get(run["urls"]["report.json"]).content)
