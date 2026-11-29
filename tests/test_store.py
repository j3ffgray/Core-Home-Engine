"""Content store and service manager, end to end (mock model and mock embedder; no GPU).

    .venv\\Scripts\\python -m pytest tests -q
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

LOCAL = ("127.0.0.1", 50000)  # admin endpoints answer loopback clients when CHS_ADMIN_KEY is unset


def make_client(**env: str) -> TestClient:
    os.environ.update({
        "CHS_MOCK": "true", "CHS_API_KEY": "", "CHS_ADMIN_KEY": "", "CHS_AMARAN_ENABLED": "false",
        "CHS_HA_ENABLED": "false", "CHS_STORE_ENABLED": "true",
        "CHS_DATA_DIR": tempfile.mkdtemp(prefix="clefserver-test-"), "CHS_STORE_EMBEDDER": "auto",
        "CHS_STORE_FRAME_INTERVAL_S": "1", **env,
    })
    from chs_server.config import get_settings

    get_settings.cache_clear()
    from chs_server.main import app

    return TestClient(app, client=LOCAL)


@pytest.fixture
def tc():
    with make_client() as client:
        wait_for(lambda: client.get("/v1/services/store").json()["health"] == "ok")
        yield client


def wait_for(check, timeout: float = 10, message: str = "condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {message}")


def png(color=(200, 30, 30), size=(32, 24)) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return buffer.getvalue()


def embedded(tc: TestClient, artifact_id: str) -> dict:
    def done():
        body = tc.get(f"/v1/store/artifacts/{artifact_id}").json()
        return body if all(r["embed_status"] in ("done", "skipped") for r in body["records"]) else None
    return wait_for(done, message="embeddings")


# --------------------------------------------------------------------------- services


def test_services_list_and_toggle(tc):
    body = tc.get("/v1/services").json()
    ids = [s["id"] for s in body["services"]]
    # the built-in services come first; extension packages (bonemap, retarget, ...) follow when present
    assert ids[:8] == ["clef", "lights", "ha", "store", "track", "image", "mesh", "rig"]
    by_id = {s["id"]: s for s in body["services"]}
    assert by_id["clef"]["state"] == "running" and by_id["clef"]["health"] == "ok"
    assert by_id["lights"]["state"] == "stopped" and by_id["lights"]["enabled"] is False
    assert by_id["store"]["ui"] == "/ui/store"
    assert body["system"]["version"]

    # store off -> its API answers 503, and the choice is saved
    stopped = tc.post("/v1/services/store/stop?wait=true").json()
    assert stopped["state"] == "stopped" and stopped["enabled"] is False
    response = tc.get("/v1/store/stats")
    assert response.status_code == 503 and response.json()["error"]["code"] == "service_stopped"
    saved = json.loads((Path(os.environ["CHS_DATA_DIR"]) / "services.json").read_text())
    assert saved["services"]["store"]["enabled"] is False
    assert tc.post("/v1/services/store/start?wait=true").json()["state"] == "running"
    assert tc.get("/v1/store/stats").status_code == 200

    # clef off -> decisions are refused; back on -> they work again
    tc.post("/v1/services/clef/stop?wait=true")
    decide = {"context": "hi", "questions": {"q": {"type": "noul"}}}
    response = tc.post("/v1/decide", json=decide)
    assert response.status_code == 503 and "stopped" in response.json()["error"]["message"]
    assert tc.get("/health").json()["services"]["clef"]["state"] == "stopped"
    tc.post("/v1/services/clef/start?wait=true")
    assert tc.post("/v1/decide", json=decide).status_code == 200

    # lights were off by default; switching them on starts the client
    assert tc.post("/v1/services/lights/start?wait=true").json()["state"] == "running"
    assert tc.get("/v1/lights/status").status_code == 200

    assert tc.get("/v1/services/nope").status_code == 404
    logs = tc.get("/v1/services/store/logs").json()["lines"]
    assert any("content store open" in line["message"] for line in logs)


def test_saved_switches_survive_restart():
    with make_client() as client:
        client.post("/v1/services/clef/stop?wait=true")
    data_dir = os.environ["CHS_DATA_DIR"]
    with make_client(CHS_DATA_DIR=data_dir) as client:
        services = {s["id"]: s for s in client.get("/v1/services").json()["services"]}
        assert services["clef"]["state"] == "stopped" and services["clef"]["enabled"] is False
        assert services["store"]["enabled"] is True


def test_ui_pages(tc):
    for path in ("/", "/ui/clef", "/ui/lights", "/ui/store"):
        response = tc.get(path)
        assert response.status_code == 200 and "<html" in response.text
    assert tc.get("/lights", follow_redirects=False).headers["location"] == "/#lights"


# --------------------------------------------------------------------------- REST upload


def test_rest_upload_and_read(tc):
    image = png()
    response = tc.post("/v1/store/artifacts", data={"text": ["a red square on a white table"], "title": "first"},
                       files=[("files", ("square.png", image, "image/png"))])
    assert response.status_code == 200, response.text
    artifact = response.json()
    assert artifact["status"] == "complete" and artifact["version"] == 1 and artifact["parent_id"] is None
    kinds = sorted(r["kind"] for r in artifact["records"])
    assert kinds == ["image", "text"]
    body = embedded(tc, artifact["id"])
    assert all(r["embed_status"] == "done" for r in body["records"])

    image_record = next(r for r in body["records"] if r["kind"] == "image")
    assert image_record["meta"] == {"width": 32, "height": 24}
    assert image_record["sha256"] == hashlib.sha256(image).hexdigest()
    assert Path(image_record["path"]).exists()
    content = tc.get(image_record["url"])
    assert content.content == image and content.headers["content-type"] == "image/png"

    text_record = next(r for r in body["records"] if r["kind"] == "text")
    assert text_record["content"] == "a red square on a white table" and text_record["path"] is None
    assert tc.get(text_record["url"]).text == "a red square on a white table"

    record = tc.get(f"/v1/store/records/{text_record['id']}?embedding=true").json()
    assert len(record["embedding"]) == 768 and record["artifacts"] == [artifact["id"]]

    listing = tc.get("/v1/store/artifacts").json()
    assert listing["total"] == 1 and listing["artifacts"][0]["kinds"] == ["image", "text"]


def test_large_text_goes_to_a_file(tc):
    big = "word " * 20000  # 100 kB > 64 kB inline limit
    artifact = tc.post("/v1/store/artifacts", data={"text": [big]}).json()
    record = artifact["records"][0]
    assert record["path"] and record["content"] is None
    assert tc.get(record["url"]).text == big
    embedded(tc, artifact["id"])


def test_search(tc):
    for text in ("the quick brown fox jumps", "invoice for march payments", "a recipe for lemon cake"):
        a = tc.post("/v1/store/artifacts", data={"text": [text]}).json()
        embedded(tc, a["id"])
    image = png((10, 200, 10))
    a = tc.post("/v1/store/artifacts", files=[("files", ("green.png", image, "image/png"))]).json()
    embedded(tc, a["id"])

    hits = tc.post("/v1/store/search", json={"text": "lemon cake recipe", "k": 2}).json()["hits"]
    assert hits[0]["record"]["content"] == "a recipe for lemon cake" and len(hits) == 2
    only_images = tc.post("/v1/store/search", json={"text": "cake", "kinds": ["image"]}).json()["hits"]
    assert [h["record"]["kind"] for h in only_images] == ["image"]
    by_file = tc.post("/v1/store/search/file", files={"file": ("q.png", image, "image/png")}).json()
    assert by_file["hits"][0]["record"]["sha256"] == hashlib.sha256(image).hexdigest()
    assert by_file["hits"][0]["score"] > 0.99


# --------------------------------------------------------------------------- WebSocket


def ws_recv(ws, *types):
    while True:
        message = ws.receive_json()
        if not types or message["type"] in types:
            return message


def test_websocket_stream_commit_and_revise(tc):
    image = png((1, 2, 3), (40, 40))
    with tc.websocket_connect("/v1/store/ws") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "artifact.begin", "id": 1, "title": "trip", "source": "phone"})
        opened = ws_recv(ws, "artifact.opened")
        artifact_id = opened["artifact_id"]
        assert opened["id"] == 1 and opened["version"] == 1 and opened["inherited"] == []

        ws.send_json({"type": "record.add", "ref": "note", "text": "we went to the beach"})
        note = ws_recv(ws, "record.stored")
        assert note["ref"] == "note" and note["record"]["kind"] == "text"

        # chunked binary upload
        ws.send_json({"type": "record.begin", "ref": "photo", "name": "beach.png", "size": len(image),
                      "sha256": hashlib.sha256(image).hexdigest()})
        assert ws_recv(ws, "record.ready")["ref"] == "photo"
        for i in range(0, len(image), 50):
            ws.send_bytes(image[i:i + 50])
        ws.send_json({"type": "record.end"})
        photo = ws_recv(ws, "record.stored")
        assert photo["record"]["kind"] == "image" and photo["record"]["size"] == len(image)

        # base64 one-shot
        ws.send_json({"type": "record.add", "ref": "audio", "name": "a.wav", "data": base64.b64encode(
            b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 40).decode()})
        assert ws_recv(ws, "record.stored")["record"]["kind"] == "audio"

        # validation: client says 4 records, only 3 arrived -> stays open
        manifest = [{"ref": "note"}, {"ref": "photo", "sha256": hashlib.sha256(image).hexdigest(), "size": len(image)},
                    {"ref": "audio"}, {"ref": "video"}]
        ws.send_json({"type": "artifact.commit", "count": 4, "records": manifest})
        incomplete = ws_recv(ws, "artifact.incomplete")
        assert incomplete["problems"]["missing"] == ["video"]
        assert incomplete["problems"]["count"] == {"expected": 4, "received": 3}

        ws.send_json({"type": "artifact.commit", "count": 3, "records": manifest[:3]})
        complete = ws_recv(ws, "artifact.complete")
        assert complete["artifact"]["status"] == "complete" and len(complete["artifact"]["records"]) == 3

        # sealed: no more records
        ws.send_json({"type": "record.add", "text": "late"})
        assert ws_recv(ws, "error")["error"]["code"] == "store_error"

        # revision: modify the note, keep the rest
        ws.send_json({"type": "artifact.begin", "parent_id": artifact_id})
        revision = ws_recv(ws, "artifact.opened")
        assert revision["version"] == 2 and revision["parent_id"] == artifact_id and len(revision["inherited"]) == 3
        ws.send_json({"type": "record.add", "ref": "note", "text": "we went to the beach at sunset",
                      "replaces": note["record"]["id"]})
        new_note = ws_recv(ws, "record.stored")
        ws.send_json({"type": "artifact.commit", "count": 1})
        v2 = ws_recv(ws, "artifact.complete")["artifact"]
        assert v2["root_id"] == artifact_id and v2["title"] == "trip"
        assert [a["id"] for a in v2["lineage"]] == [v2["id"], artifact_id]

    diff = tc.get(f"/v1/store/artifacts/{v2['id']}/diff").json()
    assert diff["against"] == artifact_id
    assert len(diff["modified"]) == 1 and diff["modified"][0]["old"]["id"] == note["record"]["id"]
    assert diff["modified"][0]["new"]["id"] == new_note["record"]["id"]
    assert len(diff["unchanged"]) == 2 and diff["added"] == [] and diff["removed"] == []

    # the original version is untouched, and unchanged records are shared, not copied
    v1 = tc.get(f"/v1/store/artifacts/{artifact_id}").json()
    assert {r["id"] for r in v1["records"]} == {note["record"]["id"], photo["record"]["id"],
                                                 next(r["id"] for r in v1["records"] if r["kind"] == "audio")}
    assert v1["children"][0]["id"] == v2["id"]
    latest = tc.get("/v1/store/artifacts?latest_only=true").json()["artifacts"]
    assert [a["id"] for a in latest] == [v2["id"]]


def test_websocket_disconnect_and_resume(tc):
    with tc.websocket_connect("/v1/store/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "artifact.begin"})
        artifact_id = ws_recv(ws, "artifact.opened")["artifact_id"]
        ws.send_json({"type": "record.add", "ref": "a", "text": "part one"})
        ws_recv(ws, "record.stored")
    wait_for(lambda: tc.get(f"/v1/store/artifacts/{artifact_id}").json()["status"] == "abandoned")
    with tc.websocket_connect("/v1/store/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "artifact.resume", "artifact_id": artifact_id})
        resumed = ws_recv(ws, "artifact.opened")
        assert resumed["resumed"] and [r["ref"] for r in resumed["records"]] == ["a"]
        ws.send_json({"type": "record.add", "ref": "b", "text": "part two"})
        ws_recv(ws, "record.stored")
        ws.send_json({"type": "artifact.commit", "records": [{"ref": "a"}, {"ref": "b"}]})
        assert len(ws_recv(ws, "artifact.complete")["artifact"]["records"]) == 2


def test_revision_removes_records(tc):
    first = tc.post("/v1/store/artifacts", data={"text": ["keep me", "drop me"]}).json()
    drop = next(r["id"] for r in first["records"] if r["content"] == "drop me")
    second = tc.post("/v1/store/artifacts", data={"parent_id": first["id"], "remove": drop, "text": ["new one"]}).json()
    assert sorted(r["content"] for r in second["records"]) == ["keep me", "new one"]
    diff = tc.get(f"/v1/store/artifacts/{second['id']}/diff").json()
    assert [r["content"] for r in diff["removed"]] == ["drop me"]
    assert [r["content"] for r in diff["added"]] == ["new one"]


# --------------------------------------------------------------------------- video


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg on PATH to make a test clip")
def test_video_frames_and_soundtrack(tc):
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "clip.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=3:size=160x120:rate=10",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-shortest", "-pix_fmt", "yuv420p",
                        str(clip)], check=True)
        data = clip.read_bytes()
    artifact = tc.post("/v1/store/artifacts", files=[("files", ("clip.mp4", data, "video/mp4"))]).json()
    records = artifact["records"]
    video = next(r for r in records if r["kind"] == "video")
    frames = [r for r in records if r["kind"] == "video_frame"]
    sound = [r for r in records if r["kind"] == "audio"]
    assert len(frames) == 3 and all(f["derived_from"] == video["id"] for f in frames)
    assert [f["meta"]["t_s"] for f in frames] == [0, 1, 2]
    assert len(sound) == 1 and sound[0]["derived_from"] == video["id"] and sound[0]["mime"] == "audio/wav"
    embedded(tc, artifact["id"])

    # replacing the video in a revision drops its frames and soundtrack too
    revised = tc.post("/v1/store/artifacts", data={"parent_id": artifact["id"], "remove": video["id"],
                                                   "text": ["video removed"]}).json()
    assert [r["kind"] for r in revised["records"]] == ["text"]


# --------------------------------------------------------------------------- EmbeddingGemma adapter


class _FakeST:
    """Records what the adapter hands sentence-transformers (the real model needs a GPU and 1.5 GB)."""

    calls: list = []

    def __init__(self, model_id, **kwargs):
        self.model_id, self.kwargs, self.device = model_id, kwargs, kwargs.get("device", "cpu")
        _FakeST.init = kwargs

    def encode(self, inputs, **kwargs):
        import numpy as np

        _FakeST.calls.append((inputs, kwargs))
        dim = _FakeST.init.get("truncate_dim") or 768
        return np.ones((len(inputs), dim), dtype=np.float32)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_gemma_adapter_inputs(monkeypatch, tmp_path):
    import sys
    import types

    from chs_server.config import Settings
    from chs_server.store.embed import GemmaEmbedder

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=_FakeST))
    settings = Settings(store_embed_dim=256, store_embed_modalities="text,image,video", store_video_embed_frames=4)
    embedder = GemmaEmbedder(settings)
    embedder.load()
    assert _FakeST.init["truncate_dim"] == 256 and _FakeST.init["config_kwargs"] == {"audio_config": None}
    assert embedder.handles("video_frame") and not embedder.handles("audio")

    _FakeST.calls.clear()
    vectors = embedder.embed("text", ["hello"])
    assert vectors[0].shape == (256,) and abs(float((vectors[0] ** 2).sum()) - 1) < 1e-5
    assert _FakeST.calls[0][1]["prompt_name"] == "Document"
    embedder.embed_query("find me")
    assert _FakeST.calls[1][1]["prompt_name"] == "SearchQuery"

    clip = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=4:size=96x64:rate=10",
                    "-f", "lavfi", "-i", "sine=duration=4", "-shortest", "-pix_fmt", "yuv420p", str(clip)], check=True)
    embedder.ffmpeg, embedder.tmp_dir = "ffmpeg", str(tmp_path)
    embedder.embed("video", [str(clip)])
    frames = _FakeST.calls[-1][0][0]["video"]
    assert 3 <= len(frames) <= 4 and frames[0].size == (96, 64)

    embedder.modalities.add("audio")
    embedder.embed("audio", [str(clip)])  # an mp4 soundtrack is decoded to WAV for the model
    assert _FakeST.calls[-1][0][0]["audio"].endswith(".wav")
    embedder.embed("image", [str(clip)])
    assert _FakeST.calls[-1][0] == [{"image": str(clip)}]


def test_clef_engine_stop_during_load_frees_model(monkeypatch):
    """Switching Clef off while the model is still loading must not leave it on the GPU."""
    import asyncio

    from chs_server.config import Settings
    from chs_server.engine import ClefEngine

    loaded = []

    def slow_load(self):
        time.sleep(0.3)
        self.model = object()
        loaded.append(True)

    monkeypatch.setattr(ClefEngine, "_load", slow_load)

    async def scenario():
        engine = ClefEngine(Settings(warmup=False))
        task = asyncio.create_task(engine.start())
        await asyncio.sleep(0.05)
        assert engine.state == "loading"
        task.cancel()
        await engine.stop()  # waits for the load to land, then unloads it
        assert loaded and engine.model is None and engine.state == "stopped"
        await asyncio.gather(task, return_exceptions=True)
        assert engine.state == "stopped"

    asyncio.run(scenario())


def test_model_loads_run_one_at_a_time():
    """The Clef engine and the store's embedder must not load transformers models concurrently."""
    import threading

    from chs_server.hfload import model_loading

    log = __import__("logging").getLogger("test")
    active, peak, lock = [0], [0], threading.Lock()

    def load():
        with model_loading("x", log):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            with lock:
                active[0] -= 1

    threads = [threading.Thread(target=load) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 1


# --------------------------------------------------------------------------- shutting the server down


def test_shutdown_stops_services_and_exits(monkeypatch):
    from chs_server import lifecycle

    exited = []
    monkeypatch.setattr(lifecycle, "exit_process", lambda: exited.append(True))
    monkeypatch.delenv("CHS_WINDOWS_SERVICE", raising=False)
    with make_client() as tc:
        wait_for(lambda: tc.get("/v1/services/store").json()["state"] == "running")
        r = tc.post("/v1/system/shutdown")
        assert r.status_code == 202 and r.json()["shutdown"]["mode"] == "console"
        assert tc.post("/v1/system/shutdown").json()["shutdown"]["requested_at"] == r.json()["shutdown"]["requested_at"]
        wait_for(lambda: exited, message="exit")
        services = {s["id"]: s for s in tc.get("/v1/services").json()["services"]}
        assert {s["state"] for s in services.values()} == {"stopped"}
        assert services["store"]["enabled"] is True and services["clef"]["enabled"] is True  # switches kept
        assert tc.get("/health").json()["shutdown"]["step"] == "exiting"
        r = tc.post("/v1/services/store/start")
        assert r.status_code == 503 and r.json()["error"]["code"] == "shutting_down"
    with make_client() as tc:  # a fresh start is not "shutting down"
        assert tc.get("/health").json()["shutdown"] is None


def test_shutdown_as_windows_service_asks_windows(monkeypatch):
    from chs_server import lifecycle

    asked, exited = [], []

    async def fake_stop(name):
        asked.append(name)
        return True

    monkeypatch.setattr(lifecycle, "_stop_windows_service", fake_stop)
    monkeypatch.setattr(lifecycle, "SERVICE_STOP_WAIT_S", 0.1)
    monkeypatch.setattr(lifecycle, "exit_process", lambda: exited.append(True))
    monkeypatch.setenv("CHS_WINDOWS_SERVICE", "CoreHomeServer")
    with make_client() as tc:
        assert tc.post("/v1/system/shutdown").json()["shutdown"]["mode"] == "windows_service"
        wait_for(lambda: exited, message="exit")
        assert asked == ["CoreHomeServer"]


def test_shutdown_needs_admin_from_the_lan():
    with make_client() as tc:
        lan = TestClient(tc.app, client=("192.168.1.50", 50000))
        r = lan.post("/v1/system/shutdown")
        assert r.status_code == 403
        assert tc.get("/health").json()["shutdown"] is None
