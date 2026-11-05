"""Point tracking and image generation services, end to end with their mock engines (no GPU).

    .venv\\Scripts\\python -m pytest tests -q

The real models are covered by the GPU self-test: ``python -m clef_server.selftest``.
"""

from __future__ import annotations

import io
import os
import tempfile
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

LOCAL = ("127.0.0.1", 50000)


def make_client(**env: str) -> TestClient:
    os.environ.update({
        "CLEF_MOCK": "true", "CLEF_API_KEY": "", "CLEF_ADMIN_KEY": "", "CLEF_AMARAN_ENABLED": "false",
        "CLEF_HA_ENABLED": "false", "CLEF_STORE_ENABLED": "false", "CLEF_MODEL_ENABLED": "false",
        "CLEF_TRACK_ENABLED": "true", "CLEF_IMAGE_ENABLED": "true",
        "CLEF_DATA_DIR": tempfile.mkdtemp(prefix="clefserver-test-"), **env,
    })
    from clef_server.config import get_settings

    get_settings.cache_clear()
    from clef_server.main import app

    return TestClient(app, client=LOCAL)


@pytest.fixture
def tc():
    with make_client() as client:
        yield client


def jpeg(size=(320, 240), color=(90, 120, 30)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def receive(ws, kind: str, limit: int = 20) -> dict:
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"no {kind} message")


# ---------------------------------------------------------------- tracking


def test_services_listed(tc):
    services = {s["id"]: s for s in tc.get("/v1/services").json()["services"]}
    assert services["track"]["state"] == "running" and services["track"]["health"] == "ok"
    assert services["image"]["state"] == "running" and services["image"]["health"] == "ok"
    assert tc.get("/ui/track").status_code == 200 and tc.get("/ui/image").status_code == 200


def test_track_session_points_and_frames(tc):
    with tc.websocket_connect("/v1/track/ws") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["mock"] is True and ready["input_px"] == 256
        ws.send_json({"type": "start", "id": "s", "points": [{"x": 160, "y": 120}, {"id": "edge", "x": 0.1, "y": 0.9, "normalized": True}]})
        started = receive(ws, "started")
        assert started["id"] == "s" and started["capacity"] == 16 and started["points"] == ["p1", "edge"]

        ws.send_bytes(jpeg())
        first = receive(ws, "tracks")
        assert first["seq"] == 0 and first["step"] == 0 and (first["width"], first["height"]) == (320, 240)
        by_id = {p["id"]: p for p in first["points"]}
        # a point is reported where it was placed on the frame it was queried
        assert by_id["p1"]["x"] == pytest.approx(160, abs=0.5) and by_id["p1"]["y"] == pytest.approx(120, abs=0.5)
        assert by_id["edge"]["x"] == pytest.approx(32, abs=0.5) and by_id["edge"]["y"] == pytest.approx(216, abs=0.5)
        assert set(first["timing"]) == {"decode_ms", "queue_ms", "gpu_ms", "total_ms"}

        ws.send_bytes(jpeg())
        assert receive(ws, "tracks")["step"] == 1

        # added mid-stream: queried at the next frame, reported from then on
        ws.send_json({"type": "points.add", "points": [{"id": "late", "x": 0.5, "y": 0.5}], "normalized": True})
        added = receive(ws, "points.added")
        assert added["ids"] == ["late"] and added["free_slots"] == 13
        ws.send_bytes(jpeg(size=(640, 480)))
        third = receive(ws, "tracks")
        assert third["step"] == 2 and [p["id"] for p in third["points"]] == ["p1", "edge", "late"]
        late = third["points"][-1]
        assert late["x"] == pytest.approx(320, abs=0.5) and late["y"] == pytest.approx(240, abs=0.5)

        ws.send_json({"type": "points.remove", "ids": ["edge", "nope"]})
        assert receive(ws, "points.removed")["ids"] == ["edge"]
        ws.send_json({"type": "frame", "id": 77, "data": "data:image/jpeg;base64," + __import__("base64").b64encode(jpeg()).decode()})
        fourth = receive(ws, "tracks")
        assert fourth["id"] == 77 and [p["id"] for p in fourth["points"]] == ["p1", "late"]

        ws.send_json({"type": "points.add", "points": [{"id": "p1", "x": 1, "y": 1}]})
        assert receive(ws, "error")["error"]["code"] == "invalid_request"  # duplicate id
        ws.send_bytes(b"not an image")
        assert "decode" in receive(ws, "error")["error"]["message"]

        ws.send_json({"type": "stats", "id": 5})
        stats = receive(ws, "stats")
        assert stats["session"]["frames_processed"] == 4 and stats["session"]["points"] == 2

        status = tc.get("/v1/track/status").json()
        assert status["sessions"] == 1 and status["frames_tracked"] == 4
        ws.send_json({"type": "stop"})
        assert receive(ws, "stopped")["reason"] == "stopped by client"
        ws.send_bytes(jpeg())
        assert receive(ws, "error")["error"]["message"].startswith("no open session")
    deadline = time.time() + 5
    while tc.get("/v1/track/status").json()["sessions"] and time.time() < deadline:
        time.sleep(0.05)
    assert tc.get("/v1/track/status").json()["sessions"] == 0


def test_track_slot_limits(tc):
    with tc.websocket_connect("/v1/track/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "start", "max_points": 20, "points": [{"x": i, "y": i} for i in range(3)]})
        assert receive(ws, "started")["capacity"] == 64
        ws.send_json({"type": "points.add", "points": [{"x": 1, "y": 1}] * 62})
        assert receive(ws, "error")["error"]["code"] == "track_error"
        ws.send_json({"type": "start", "max_points": 5000})
        assert "at most" in receive(ws, "error")["error"]["message"]


def test_track_policy_all_keeps_every_frame(tc):
    with tc.websocket_connect("/v1/track/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "start", "policy": "all", "points": [{"x": 10, "y": 10}]})
        receive(ws, "started")
        for _ in range(6):
            ws.send_bytes(jpeg())
        seqs = [receive(ws, "tracks")["seq"] for _ in range(6)]
        assert seqs == list(range(6))


def test_track_sessions_batch_together():
    import asyncio

    from clef_server.config import Settings
    from clef_server.track.engine import Frame, MockTrackEngine, decode_frame

    async def scenario():
        engine = MockTrackEngine(Settings(mock=True, track_warmup=False))
        engine.state = "ready"
        sessions = [engine.open_session(max_points=4) for _ in range(3)] + [engine.open_session(max_points=100)]
        for s in sessions:
            s.add_points([{"x": 5, "y": 5}])
            rgb, w, h = decode_frame(jpeg(), engine.input_size)
            s.frames.append(Frame(0, rgb, w, h, 0.0, 0.0))
        await engine._drain(asyncio.get_running_loop())  # what the loop does once frames are waiting
        results = [s.outbox.get_nowait() for s in sessions]
        await engine.stop()
        return results

    results = asyncio.run(scenario())
    assert all(r["type"] == "tracks" for r in results)
    # the three 16-slot sessions go through as one batch; the 256-slot one can't join them
    assert [r["batch"] for r in results] == [3, 3, 3, 1]


def test_bucket_and_coordinates():
    from clef_server.track.engine import COORD, Frame, Session, bucket_for

    assert [bucket_for(n, 1024) for n in (1, 16, 17, 64, 65, 1024)] == [16, 16, 64, 64, 256, 1024]
    with pytest.raises(Exception):
        bucket_for(100, 64)
    s = Session(capacity=16)
    s.add_points([{"x": 400, "y": 100}])
    s.step = 7
    s.inject(Frame(seq=7, rgb=np.zeros((1, 1, 3), np.uint8), width=800, height=200, received=0, decoded=0))
    t, y, x = s.query[0]
    assert (t, y, x) == (7, pytest.approx(100 * COORD / 200), pytest.approx(400 * COORD / 800))
    assert s.query[1, 0] > 1e8  # empty slots are "not queried yet"


# ---------------------------------------------------------------- image generation


def image_frame(ws) -> tuple[dict, bytes]:
    meta = receive(ws, "image")
    return meta, ws.receive_bytes()


def test_image_session_renders_latest_params(tc):
    from PIL import Image

    with tc.websocket_connect("/v1/image/ws") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["params"]["width"] == 512 and ready["params"]["steps"] == 4
        ws.send_json({"type": "set", "id": 1, "prompt": "a lighthouse", "seed": 3})
        params = receive(ws, "params")
        assert params["id"] == 1 and params["params"]["prompt"] == "a lighthouse"
        meta, data = image_frame(ws)
        assert meta["seed"] == 3 and meta["mime"] == "image/jpeg" and meta["bytes"] == len(data)
        assert Image.open(io.BytesIO(data)).size == (512, 512)

        ws.send_json({"type": "set", "width": 300, "height": 770, "format": "png"})  # snapped to multiples of 16
        receive(ws, "params")
        meta, data = image_frame(ws)
        assert (meta["width"], meta["height"]) == (304, 768) and meta["format"] == "png"
        assert Image.open(io.BytesIO(data)).format == "PNG"

        ws.send_json({"type": "set", "steps": 2})
        receive(ws, "params")
        meta, _ = image_frame(ws)
        assert meta["steps"] == 2

        ws.send_json({"type": "set", "mode": "bogus"})
        assert receive(ws, "error")["error"]["code"] == "invalid_request"


def test_image_reference_and_continuous(tc):
    with tc.websocket_connect("/v1/image/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "set", "prompt": "x", "seed": 10, "width": 256, "height": 256})
        image_frame(ws)
        ws.send_bytes(jpeg(size=(640, 480)))  # binary = reference image #0, queues a frame
        meta, _ = image_frame(ws)
        stats = None
        ws.send_json({"type": "stats"})
        stats = receive(ws, "stats")
        assert stats["session"]["refs"] == 1

        ws.send_json({"type": "set", "mode": "continuous", "variation": 0.5})
        seen = []
        while len(seen) < 5:
            meta, _ = image_frame(ws)
            seen.append((meta["seed"], meta["phase"]))
        assert len({s for s, _ in seen}) >= 2  # drifted on to the next seed
        ws.send_json({"type": "pause"})
        assert receive(ws, "params")["paused"] is True


def test_image_rest_generate(tc):
    from PIL import Image

    r = tc.post("/v1/image/generate", json={"prompt": "hello", "width": 384, "height": 256, "seed": 9, "format": "webp"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
    assert r.headers["x-image-seed"] == "9" and float(r.headers["x-image-render-ms"]) > 0
    assert Image.open(io.BytesIO(r.content)).size == (384, 256)
    bad = tc.post("/v1/image/generate", json={"prompt": "x", "images": ["!!!"]})
    assert bad.status_code == 400


def test_stopping_services(tc):
    tc.post("/v1/services/track/stop?wait=true")
    tc.post("/v1/services/image/stop?wait=true")
    assert tc.get("/v1/track/status").json()["error"]["code"] == "service_stopped"
    assert tc.post("/v1/image/generate", json={"prompt": "x"}).status_code == 503
    with tc.websocket_connect("/v1/track/ws") as ws:
        assert ws.receive_json()["error"]["code"] == "service_stopped"
    tc.post("/v1/services/track/start?wait=true")
    assert tc.get("/v1/services/track").json()["state"] == "running"


# ---------------------------------------------------------------- shared GPU guards


class _FakeCuda:
    def __init__(self, free_gb: float, total_gb: float = 25.0, reserved_gb: float = 0.0) -> None:
        self.free, self.total, self.reserved = free_gb * 1e9, total_gb * 1e9, reserved_gb * 1e9
        self.fraction = None

    def empty_cache(self) -> None:
        pass

    def mem_get_info(self, device):
        return self.free, self.total

    def memory_reserved(self, device):
        return self.reserved

    def current_device(self):
        return 0

    def set_per_process_memory_fraction(self, fraction, index):
        self.fraction = (fraction, index)


def _fake_torch(**kw):
    import types

    return types.SimpleNamespace(cuda=_FakeCuda(**kw))


def test_require_free_refuses_a_model_that_wont_fit():
    import types

    from clef_server.config import Settings
    from clef_server.gpu import GpuMemoryError, require_free

    cuda = types.SimpleNamespace(type="cuda", index=0)
    settings = Settings(gpu_memory_fraction=0.95)
    require_free(_fake_torch(free_gb=14), cuda, settings, 11.9, "klein", "hint")  # fits
    with pytest.raises(GpuMemoryError) as err:
        require_free(_fake_torch(free_gb=9.5), cuda, settings, 11.9, "Image generation", "Switch Clef off.")
    assert "needs about 11.9 GB" in str(err.value) and "9.5 GB" in str(err.value) and "Switch Clef off." in str(err.value)
    # the allocator cap counts too: plenty free on the card, but this process has reserved up to its share
    with pytest.raises(GpuMemoryError):
        require_free(_fake_torch(free_gb=14, reserved_gb=14), cuda, settings, 11.9, "x", "")
    # switched off, and never on the CPU
    require_free(_fake_torch(free_gb=1), cuda, Settings(gpu_memory_check=False), 11.9, "x", "")
    require_free(_fake_torch(free_gb=1), types.SimpleNamespace(type="cpu", index=None), settings, 11.9, "x", "")


def test_prepare_cuda_caps_the_allocator_once():
    import types

    from clef_server import gpu
    from clef_server.config import Settings

    gpu._capped.clear()
    torch = _fake_torch(free_gb=20)
    gpu.prepare_cuda(torch, types.SimpleNamespace(type="cuda", index=0), Settings(gpu_memory_fraction=0.9))
    assert torch.cuda.fraction == (0.9, 0)
    torch.cuda.fraction = None
    gpu.prepare_cuda(torch, types.SimpleNamespace(type="cuda", index=0), Settings(gpu_memory_fraction=0.9))
    assert torch.cuda.fraction is None  # already capped
    gpu._capped.clear()
    gpu.prepare_cuda(torch, types.SimpleNamespace(type="cuda", index=0), Settings(gpu_memory_fraction=0))
    assert torch.cuda.fraction is None  # 0 = no cap
    gpu._capped.clear()


def test_event_streams_end_when_the_server_stops():
    import asyncio
    import types

    from clef_server import api_lights, lifecycle

    class Amaran:
        def subscribe(self):
            return asyncio.Queue()

        def unsubscribe(self, q):
            self.unsubscribed = True

        def snapshot(self):
            return {}

        def info(self):
            return {}

    amaran = Amaran()

    async def scenario():
        request = types.SimpleNamespace(app=types.SimpleNamespace(state=types.SimpleNamespace(amaran=amaran)))

        async def never():
            return False

        request.is_disconnected = never
        original = api_lights.client
        api_lights.client = lambda r: amaran
        try:
            response = await api_lights.events(request)
            chunks = response.body_iterator
            first = await chunks.__anext__()
            lifecycle.server = types.SimpleNamespace(should_exit=True)
            started = asyncio.get_running_loop().time()
            with pytest.raises(StopAsyncIteration):
                await chunks.__anext__()
            return first, asyncio.get_running_loop().time() - started
        finally:
            api_lights.client = original
            lifecycle.server = None

    first, waited = asyncio.run(scenario())
    assert "snapshot" in first and waited < 2.5 and amaran.unsubscribed


def test_gpu_overview_endpoint(tc):
    body = tc.get("/v1/system/gpu").json()
    by_id = {r["id"]: r for r in body["services"]}
    assert set(by_id) == {"clef", "lights", "ha", "store", "track", "image", "mesh"} - {"lights", "ha"}
    assert body["card"]["available"] is False and "mock" in body["card"]["reason"]  # no torch in mock mode
    assert by_id["track"]["state"] == "running" and by_id["track"]["unit"] == "frames"
    assert by_id["clef"]["state"] == "stopped" and by_id["clef"]["per_s"] is None
    # work done shows up as a rate between polls
    with tc.websocket_connect("/v1/track/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "start", "policy": "all", "points": [{"x": 1, "y": 1}]})
        receive(ws, "started")
        tc.get("/v1/system/gpu")
        for _ in range(5):
            ws.send_bytes(jpeg())
            receive(ws, "tracks")
        time.sleep(1.1)
        track = {r["id"]: r for r in tc.get("/v1/system/gpu").json()["services"]}["track"]
    assert track["per_s"] and track["per_s"] > 0 and track["note"].startswith("1 session")
