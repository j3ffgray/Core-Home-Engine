"""End-to-end tests: ClefServer (mock model) <-> lights API <-> fake Amaran Desktop.

    .venv\\Scripts\\python -m pytest tests -q
"""

from __future__ import annotations

import base64
import os
import time

import pytest
from fastapi.testclient import TestClient

LOCAL = ("127.0.0.1", 50000)  # admin endpoints answer loopback clients when CLEF_ADMIN_KEY is unset

from tests.fake_amaran import FakeAmaran

KEY = os.urandom(32)


def make_client(fake: FakeAmaran, *, path: str = "/ws", api_key: str | None = None, protocol: str = "auto"):
    os.environ.update({
        "CLEF_MOCK": "true", "CLEF_API_KEY": "", "CLEF_ADMIN_KEY": "", "CLEF_AMARAN_ENABLED": "true",
        "CLEF_HA_ENABLED": "false",
        # first URL is dead on purpose: the client must fall through to the next one
        "CLEF_AMARAN_URL": f"ws://127.0.0.1:9/ws,ws://127.0.0.1:{fake.port}{path}",
        "CLEF_AMARAN_PROTOCOL": protocol, "CLEF_AMARAN_TIMEOUT_S": "1.5", "CLEF_AMARAN_RECONNECT_S": "0.2",
        "CLEF_AMARAN_API_KEY": api_key or "",
    })
    from clef_server.config import get_settings

    get_settings.cache_clear()
    from clef_server.main import app

    return TestClient(app, client=LOCAL)


def wait_ready(tc: TestClient, lights: int = 2, timeout: float = 10) -> dict:
    deadline = time.time() + timeout
    body: dict = {}
    while time.time() < deadline:
        body = tc.get("/v1/lights").json()
        if body.get("connected") and len(body.get("lights", [])) == lights and all(
                "power" in l["state"] for l in body["lights"]):
            return body
        time.sleep(0.05)
    raise AssertionError(f"lights never became ready: {body}")


@pytest.fixture
def v2():
    fake = FakeAmaran(key=KEY)
    fake.start_in_thread()
    with make_client(fake, api_key=base64.b64encode(KEY).decode()) as tc:
        yield fake, tc
    fake.stop()


def light(body: dict, light_id: str) -> dict:
    return next(l for l in body["lights"] if l["id"] == light_id)


def test_discovery_and_state(v2):
    fake, tc = v2
    body = wait_ready(tc)
    assert body["status"]["protocol"] == 2 and body["status"]["api_key"] == "base64"
    key = light(body, "key-light")
    assert key["state"]["power"] is True and key["state"]["intensity"] == 80.0 and key["state"]["cct"] == 5600
    assert key["cct_range"] == [2700, 6500]
    assert light(body, "fill-light")["state"]["power"] is False
    assert [s["id"] for s in body["scenes"]] == ["interview"]
    assert body["all_node_id"] == "ALL"
    assert tc.get("/v1/lights/presets").json()["presets"][0]["name"] == "Warm key"
    health = tc.get("/health").json()
    assert health["amaran"]["connected"] is True and health["amaran"]["lights"] == 2
    # every v2 request carried a token that decrypts with the API key (the fake rejects others)
    assert all(m.get("token") for m in fake.received)


def test_set_by_name_slug_and_node_id(v2):
    fake, tc = v2
    wait_ready(tc)
    r = tc.post("/v1/lights/Key Light", json={"intensity": 42.5, "cct": 4300})
    assert r.status_code == 200, r.text
    assert light(r.json(), "key-light")["state"] == {**light(r.json(), "key-light")["state"],
                                                     "intensity": 42.5, "cct": 4300, "mode": "cct"}
    assert fake.lights["A1"]["intensity"] == 425 and fake.lights["A1"]["cct"] == 4300

    r = tc.post("/v1/lights/B2", json={"power": True, "intensity": 10})
    assert r.status_code == 200 and fake.lights["B2"]["sleep"] is False and fake.lights["B2"]["intensity"] == 100
    sent = [m["action"] for m in fake.received if m.get("node_id") == "B2" and m["action"].startswith("set_")]
    assert sent[-2:] == ["set_sleep", "set_intensity"]  # wake first

    r = tc.post("/v1/lights/fill-light", json={"power": False, "intensity": 5})
    assert fake.lights["B2"]["sleep"] is True and fake.lights["B2"]["intensity"] == 50
    sent = [m["action"] for m in fake.received if m.get("node_id") == "B2" and m["action"].startswith("set_")]
    assert sent[-1] == "set_sleep"  # sleep last


def test_all_and_lists_and_scenes(v2):
    fake, tc = v2
    wait_ready(tc)
    r = tc.post("/v1/lights/all/off")
    assert r.status_code == 200
    assert all(l["sleep"] for l in fake.lights.values())
    assert all(l["state"]["power"] is False for l in r.json()["lights"])
    assert fake.received[-1]["node_id"] == "ALL"  # one command to the app's All node

    r = tc.post("/v1/lights/key-light,fill-light/on")
    assert len(r.json()["lights"]) == 2 and not any(l["sleep"] for l in fake.lights.values())

    r = tc.post("/v1/lights/interview", json={"intensity": 55})
    assert r.status_code == 200 and r.json()["scenes"][0]["id"] == "interview"
    assert fake.lights["A1"]["intensity"] == 550


def test_adjust_toggle_hsi_color_effect_quickshot_raw(v2):
    fake, tc = v2
    wait_ready(tc)
    r = tc.post("/v1/lights/key-light/adjust", json={"intensity": -30, "cct": 200})
    assert r.status_code == 200
    s = light(r.json(), "key-light")["state"]
    assert s["intensity"] == 50.0 and s["cct"] == 5800 and fake.lights["A1"]["cct"] == 5800

    r = tc.post("/v1/lights/fill-light/toggle")
    assert light(r.json(), "fill-light")["state"]["power"] is True and fake.lights["B2"]["sleep"] is False

    r = tc.post("/v1/lights/key-light", json={"hue": 200, "saturation": 70})  # intensity taken from cache
    assert r.status_code == 200 and fake.received[-1]["args"] == {"hue": 200.0, "sat": 70.0, "intensity": 500}
    r = tc.post("/v1/lights/key-light", json={"color": "ff5500", "intensity": 20})
    assert fake.received[-1]["args"] == {"color": "#FF5500", "intensity": 200}
    assert light(r.json(), "key-light")["state"]["mode"] == "rgb"
    r = tc.post("/v1/lights/key-light", json={"effect": "candle"})
    assert fake.received[-1]["action"] == "set_system_effect"

    assert tc.post("/v1/lights/quickshots/q1").status_code == 200
    r = tc.post("/v1/lights/command", json={"action": "get_cct", "target": "fill-light"})
    assert r.status_code == 200 and r.json()["data"]["cct"] == 3200


def test_validation_and_errors(v2):
    fake, tc = v2
    wait_ready(tc)
    assert tc.post("/v1/lights/key-light", json={"cct": 5600, "color": "#ffffff"}).status_code == 422
    assert tc.post("/v1/lights/key-light", json={}).status_code == 422
    assert tc.post("/v1/lights/key-light", json={"intensity": 120}).status_code == 422
    r = tc.post("/v1/lights/key-light", json={"cct": 9000})  # outside 2700-6500
    assert r.status_code == 400 and "outside" in r.json()["error"]["message"]
    r = tc.post("/v1/lights/nope", json={"power": True})
    assert r.status_code == 404 and r.json()["error"]["code"] == "light_not_found"
    r = tc.post("/v1/lights/command", json={"action": "fly_to_moon", "node_id": "A1"})
    assert r.status_code == 502 and r.json()["error"]["code"] == "amaran_error"


def test_events_update_cache(v2):
    fake, tc = v2
    wait_ready(tc)
    fake.emit({"type": "event", "event": "intensity_changed", "node_id": "A1", "data": 123})
    fake.emit({"type": "event", "event": "sleep_changed", "node_id": "B2", "data": False})
    deadline = time.time() + 3
    while time.time() < deadline:
        body = tc.get("/v1/lights").json()
        if light(body, "key-light")["state"]["intensity"] == 12.3 and light(body, "fill-light")["state"]["power"]:
            break
        time.sleep(0.05)
    else:
        raise AssertionError(body)


def test_refresh_reads_real_state(v2):
    fake, tc = v2
    wait_ready(tc)
    fake.lights["A1"]["intensity"] = 990  # changed behind our back, no event
    r = tc.get("/v1/lights/key-light?refresh=true")
    assert light(r.json(), "key-light")["state"]["intensity"] == 99.0


def test_api_key_protects_lights(v2):
    fake, tc = v2
    tc.app.state.settings.api_key = "secret"
    try:
        assert tc.get("/v1/lights").status_code == 401
        assert tc.get("/v1/lights", headers={"X-API-Key": "secret"}).status_code == 200
    finally:
        tc.app.state.settings.api_key = None


def test_wrong_key_is_rejected_by_app():
    fake = FakeAmaran(key=KEY)
    fake.start_in_thread()
    try:
        with make_client(fake, api_key=base64.b64encode(os.urandom(32)).decode()) as tc:
            # Poll rather than sleep: the first URL is a dead port on purpose, and on Windows a refused
            # localhost connection takes ~2 s (TCP retries) before the client moves on to the fake app.
            deadline = time.time() + 10
            while True:
                status = tc.get("/v1/lights/status").json()
                if (status["connected"] and status["discovery_error"]) or time.time() > deadline:
                    break
                time.sleep(0.05)
            assert status["connected"] is True and status["lights"] == 0  # discovery rejected
            assert "invalid token" in status["discovery_error"]
            r = tc.post("/v1/lights/command", json={"action": "get_device_list"})
            assert r.status_code == 502 and r.json()["error"]["amaran_code"] == 401
    finally:
        fake.stop()


def test_legacy_v1_protocol():
    fake = FakeAmaran(legacy=True, all_node=False)
    fake.start_in_thread()
    try:
        with make_client(fake, path="", api_key="bXkta2V5") as tc:
            body = wait_ready(tc, timeout=15)
            assert body["status"]["protocol"] == 1
            # legacy: API key goes in client_id, action in "type"
            sent = [m for m in fake.received if m.get("type") == "get_device_list"][-1]
            assert sent["client_id"] == "bXkta2V5" and sent["version"] == 1
            r = tc.post("/v1/lights/all", json={"intensity": 25})  # no All node -> per light
            assert r.status_code == 200, r.text
            assert fake.lights["A1"]["intensity"] == 250 and fake.lights["B2"]["intensity"] == 250
    finally:
        fake.stop()


def test_app_not_running_gives_503():
    os.environ.update({"CLEF_MOCK": "true", "CLEF_AMARAN_URL": "ws://127.0.0.1:9/ws", "CLEF_AMARAN_RECONNECT_S": "0.2"})
    from clef_server.config import get_settings

    get_settings.cache_clear()
    from clef_server.main import app

    with TestClient(app, client=LOCAL) as tc:
        time.sleep(0.3)
        r = tc.post("/v1/lights/key-light", json={"power": True})
        assert r.status_code == 503 and r.json()["error"]["code"] == "amaran_unavailable"
        assert tc.get("/health").json()["amaran"]["connected"] is False


def test_missing_package_is_reported_not_retried(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "cryptography", None)  # makes "import cryptography" raise ImportError
    os.environ.update({"CLEF_MOCK": "true", "CLEF_AMARAN_URL": "ws://127.0.0.1:9/ws"})
    from clef_server.config import get_settings

    get_settings.cache_clear()
    from clef_server.main import app

    with TestClient(app, client=LOCAL) as tc:
        status = tc.get("/v1/lights/status").json()
        assert status["state"] == "error" and "cryptography" in status["last_error"]
        r = tc.post("/v1/lights/key-light/on")
        assert r.status_code == 503 and "cryptography" in r.json()["error"]["message"]
