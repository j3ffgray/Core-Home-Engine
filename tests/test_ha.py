"""End-to-end tests: ClefServer <-> /v1/ha <-> fake Home Assistant, plus the admin key rules."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.fake_ha import TOKEN, FakeHA

LOCAL = ("127.0.0.1", 50000)
LAN = ("192.168.1.50", 50000)
ADMIN = "admin-secret"


def make_client(fake: FakeHA | None, *, token: str = TOKEN, admin_key: str = "", api_key: str = "",
                client=LOCAL, data_dir: str | None = None, confirm: str = "1.5", url: str | None = None) -> TestClient:
    os.environ.update({
        "CLEF_MOCK": "true", "CLEF_API_KEY": api_key, "CLEF_ADMIN_KEY": admin_key,
        "CLEF_AMARAN_ENABLED": "false", "CLEF_STORE_ENABLED": "false",
        "CLEF_HA_ENABLED": "true",
        "CLEF_HA_URL": url if url is not None else (f"http://127.0.0.1:{fake.port}" if fake else ""),
        "CLEF_HA_TOKEN": token, "CLEF_HA_TIMEOUT_S": "2", "CLEF_HA_RECONNECT_S": "0.2", "CLEF_HA_CONFIRM_S": confirm,
        "CLEF_DATA_DIR": data_dir or tempfile.mkdtemp(prefix="clefserver-ha-"),
    })
    from clef_server.config import get_settings

    get_settings.cache_clear()
    from clef_server.main import app

    return TestClient(app, client=client)


def wait_for(check, timeout: float = 10, message: str = "condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {message}")


def wait_connected(tc: TestClient) -> dict:
    return wait_for(lambda: (lambda b: b if b.get("connected") and b.get("discovered_at") else None)(
        tc.get("/v1/ha/status").json()), message="HA connection")


@pytest.fixture
def fake():
    fake = FakeHA()
    fake.start_in_thread()
    yield fake
    fake.stop()


@pytest.fixture
def tc(fake):
    with make_client(fake) as client:
        wait_connected(client)
        yield client


def admin_list(tc) -> dict:
    return {e["entity_id"]: e for e in tc.get("/v1/ha/admin/entities").json()["entities"]}


def expose(tc, entity_id: str, exposure: str | None = None, alias=..., headers=None):
    body = {}
    if exposure is not None:
        body["exposure"] = exposure
    if alias is not ...:
        body["alias"] = alias
    return tc.put(f"/v1/ha/admin/entities/{entity_id}", json=body, headers=headers or {})


# --------------------------------------------------------------------------- discovery and exposure


def test_discovers_lights_and_switches_only_and_hides_them(tc, fake):
    status = tc.get("/v1/ha/status").json()
    assert status["ha_version"] == "2026.10.1" and status["lights"] == 3 and status["switches"] == 1
    every = admin_list(tc)
    assert set(every) == {"light.desk_lamp", "light.porch", "light.garage", "switch.fan_plug"}  # no sensor
    desk = every["light.desk_lamp"]
    assert desk["exposure"] == "hidden" and desk["name"] == "Desk Lamp" and desk["area"] == "Office"
    assert desk["state"] == {"power": True, "brightness": 80.0, "raw": "on"}
    assert desk["capabilities"] == {"brightness": True, "transition": True}
    assert every["light.porch"]["capabilities"] == {"brightness": False, "transition": False}
    assert every["light.porch"]["state"]["brightness"] is None
    assert every["light.garage"]["available"] is False
    assert every["switch.fan_plug"]["state"]["power"] is False

    # experiments see nothing until something is exposed; hidden looks like missing
    assert tc.get("/v1/ha/entities").json()["entities"] == []
    r = tc.get("/v1/ha/entities/light.desk_lamp")
    assert r.status_code == 404 and r.json()["error"]["code"] == "entity_not_found"
    assert tc.post("/v1/ha/entities/light.desk_lamp/on").status_code == 404
    assert not fake.calls
    services = {s["id"]: s for s in tc.get("/v1/services").json()["services"]}
    assert services["ha"]["health"] == "ok" and "0 exposed" in services["ha"]["summary"]


def test_read_only_and_control(tc, fake):
    assert expose(tc, "light.desk_lamp", "read").json()["entity"]["exposure"] == "read"
    assert [e["entity_id"] for e in tc.get("/v1/ha/entities").json()["entities"]] == ["light.desk_lamp"]
    assert tc.get("/v1/ha/entities/light.desk_lamp").json()["entities"][0]["state"]["power"] is True
    r = tc.post("/v1/ha/entities/light.desk_lamp/off")
    assert r.status_code == 403 and r.json()["error"]["code"] == "entity_read_only"
    assert not fake.calls

    expose(tc, "light.desk_lamp", "control")
    body = tc.post("/v1/ha/entities/light.desk_lamp/off").json()
    assert body["results"][0]["service"] == "light.turn_off" and body["results"][0]["confirmed"] is True
    assert body["entities"][0]["state"]["power"] is False
    assert fake.calls[-1]["target"] == {"entity_id": "light.desk_lamp"}

    # exposure is saved and survives a restart of the service
    saved = json.loads((Path(os.environ["CLEF_DATA_DIR"]) / "homeassistant.json").read_text())
    assert saved["entities"]["light.desk_lamp"]["exposure"] == "control"
    tc.post("/v1/services/ha/restart?wait=true")
    wait_connected(tc)
    assert admin_list(tc)["light.desk_lamp"]["exposure"] == "control"

    # hiding it again takes it away from experiments
    expose(tc, "light.desk_lamp", "hidden")
    assert tc.post("/v1/ha/entities/light.desk_lamp/on").status_code == 404


def test_brightness_transition_adjust_and_toggle(tc, fake):
    expose(tc, "light.desk_lamp", "control")
    body = tc.post("/v1/ha/entities/light.desk_lamp", json={"brightness": 40, "transition": 2}).json()
    call = fake.calls[-1]
    assert (call["domain"], call["service"]) == ("light", "turn_on")
    assert call["service_data"] == {"brightness_pct": 40, "transition": 2}
    assert body["entities"][0]["state"]["brightness"] == 40.0

    tc.post("/v1/ha/entities/light.desk_lamp/adjust", json={"brightness": -10})
    assert fake.calls[-1]["service_data"] == {"brightness_step_pct": -10}
    assert admin_list(tc)["light.desk_lamp"]["state"]["brightness"] == pytest.approx(29.8, abs=0.5)

    tc.post("/v1/ha/entities/light.desk_lamp", json={"brightness": 0})  # 0 means off
    assert fake.calls[-1]["service"] == "turn_off"
    tc.post("/v1/ha/entities/light.desk_lamp/toggle", json={"transition": 1})
    assert fake.calls[-1]["service"] == "toggle" and fake.calls[-1]["service_data"] == {"transition": 1}
    assert admin_list(tc)["light.desk_lamp"]["state"]["power"] is True
    tc.post("/v1/ha/entities/light.desk_lamp", json={"power": True})
    assert fake.calls[-1]["service_data"] == {}


def test_switches_onoff_lights_and_validation(tc, fake):
    expose(tc, "switch.fan_plug", "control", alias="fan")
    expose(tc, "light.porch", "control")
    expose(tc, "light.garage", "control")

    body = tc.post("/v1/ha/entities/fan/on").json()
    assert (fake.calls[-1]["domain"], fake.calls[-1]["service"]) == ("switch", "turn_on")
    assert body["entities"][0]["id"] == "fan" and body["entities"][0]["state"]["power"] is True

    r = tc.post("/v1/ha/entities/fan", json={"brightness": 50})
    assert r.status_code == 400 and "on/off only" in r.json()["error"]["message"]
    r = tc.post("/v1/ha/entities/light.porch", json={"brightness": 50})
    assert r.status_code == 400
    r = tc.post("/v1/ha/entities/light.porch/adjust", json={"brightness": 5})
    assert r.status_code == 400
    # a fade on a light that can't fade is dropped and reported, not refused
    body = tc.post("/v1/ha/entities/light.porch/on", json={"transition": 3}).json()
    assert body["results"][0]["ignored"] == ["transition"] and fake.calls[-1]["service_data"] == {}

    r = tc.post("/v1/ha/entities/light.garage/on")
    assert r.status_code == 503 and r.json()["error"]["code"] == "entity_unavailable"
    assert tc.post("/v1/ha/entities/fan", json={}).status_code == 422
    assert tc.post("/v1/ha/entities/fan", json={"power": False, "brightness": 20}).status_code == 400
    assert tc.post("/v1/ha/entities/light.desk_lamp?admin=true", json={"power": True, "brightness": 0}).status_code == 400
    assert tc.post("/v1/ha/entities/fan", json={"power": True, "colour": "red"}).status_code == 422


def test_comma_lists_partial_failure_and_aliases(tc, fake):
    expose(tc, "switch.fan_plug", "control", alias="fan")
    expose(tc, "light.desk_lamp", "control", alias="desk")
    expose(tc, "light.garage", "control")
    body = tc.post("/v1/ha/entities/desk,fan/off").json()
    assert {e["entity_id"] for e in body["entities"]} == {"light.desk_lamp", "switch.fan_plug"}
    body = tc.post("/v1/ha/entities/fan,light.garage/on").json()
    assert body["errors"][0]["entity_id"] == "light.garage" and body["errors"][0]["code"] == "entity_unavailable"
    assert body["entities"][1]["entity_id"] == "light.garage"

    # aliases are unique, validated, and can be cleared
    r = expose(tc, "light.porch", alias="desk")
    assert r.status_code == 400 and "already belongs" in r.json()["error"]["message"]
    assert expose(tc, "light.porch", alias="Bad Alias!").status_code == 400
    assert expose(tc, "sensor.temperature", "control").status_code == 400
    assert expose(tc, "light.desk_lamp", alias=None).json()["entity"]["alias"] is None
    assert tc.get("/v1/ha/entities/desk").status_code == 404
    # read-only anywhere in a list blocks the whole command before anything is sent
    expose(tc, "light.desk_lamp", "read")
    sent = len(fake.calls)
    assert tc.post("/v1/ha/entities/fan,light.desk_lamp/on").status_code == 403
    assert len(fake.calls) == sent


def test_external_changes_and_events(tc, fake):
    expose(tc, "switch.fan_plug", "control")
    fake.external_change("switch.fan_plug", "on")
    wait_for(lambda: tc.get("/v1/ha/entities/switch.fan_plug").json()["entities"][0]["state"]["power"] is True,
             message="wall switch change")
    # an entity added in HA shows up hidden; one removed disappears
    fake.external_change("light.new_strip", "off", friendly_name="New Strip", supported_color_modes=["brightness"])
    wait_for(lambda: "light.new_strip" in admin_list(tc), message="new entity")
    assert admin_list(tc)["light.new_strip"]["exposure"] == "hidden"
    assert tc.get("/v1/ha/entities").json()["entities"][0]["entity_id"] == "switch.fan_plug"
    fake.external_change("light.new_strip", None)
    wait_for(lambda: "light.new_strip" not in admin_list(tc), message="removed entity")


def test_event_stream_respects_exposure(fake):
    with make_client(fake) as tc:
        wait_connected(tc)
        expose(tc, "switch.fan_plug", "read")
        ha = tc.app.state.ha
        experiment, admin = ha.subscribe(False), ha.subscribe(True)
        fake.external_change("light.desk_lamp", "off")  # hidden: admins only
        fake.external_change("switch.fan_plug", "on")
        wait_for(lambda: admin.qsize() >= 2 and experiment.qsize() >= 1, message="events")
        time.sleep(0.2)
        seen = [experiment.get_nowait() for _ in range(experiment.qsize())]
        assert [e["entity"]["entity_id"] for e in seen] == ["switch.fan_plug"]
        expose(tc, "switch.fan_plug", "hidden")
        assert experiment.get_nowait() == {"type": "removed", "entity_id": "switch.fan_plug"}
        ha.unsubscribe(experiment)
        ha.unsubscribe(admin)


def test_unconfirmed_when_ha_reports_nothing():
    fake = FakeHA(report_states=False)
    fake.start_in_thread()
    try:
        with make_client(fake, confirm="0.3") as tc:
            wait_connected(tc)
            expose(tc, "switch.fan_plug", "control")
            body = tc.post("/v1/ha/entities/switch.fan_plug/on").json()
            assert body["results"][0]["confirmed"] is False
    finally:
        fake.stop()


def test_bad_token_is_not_retried():
    fake = FakeHA()
    fake.start_in_thread()
    try:
        with make_client(fake, token="wrong") as tc:
            svc = wait_for(lambda: (lambda s: s if s["health"] == "error" else None)(
                tc.get("/v1/services/ha").json()), message="auth failure")
            assert "token rejected" in svc["summary"]
            time.sleep(0.8)  # reconnect interval is 0.2s; a retry would show up here
            assert fake.auth_attempts == 1
            assert tc.post("/v1/ha/entities/x/on").status_code == 503
    finally:
        fake.stop()


def test_unconfigured_and_switched_off():
    with make_client(None, token="", url="") as tc:
        svc = wait_for(lambda: (lambda s: s if s["state"] == "running" else None)(
            tc.get("/v1/services/ha").json()), message="service up")
        assert svc["health"] == "warn" and "CLEF_HA_URL" in svc["summary"]
        tc.post("/v1/services/ha/stop?wait=true")
        r = tc.get("/v1/ha/entities")
        assert r.status_code == 503 and r.json()["error"]["code"] == "ha_unavailable"


def test_reconnects_after_ha_restart(fake):
    with make_client(fake) as tc:
        wait_connected(tc)
        port = fake.port
        fake.stop()
        wait_for(lambda: not tc.get("/v1/ha/status").json()["connected"], message="disconnect")
        again = FakeHA()
        again.start_in_thread(port)
        try:
            wait_connected(tc)
        finally:
            again.stop()


# --------------------------------------------------------------------------- admin key


def test_admin_from_lan_needs_admin_key(fake):
    with make_client(fake, admin_key=ADMIN, api_key="user-key", client=LAN) as tc:
        user = {"X-API-Key": "user-key"}
        wait_for(lambda: tc.get("/v1/ha/status", headers=user).json().get("connected"), message="connect")
        # the ordinary key can't change exposure, switch services or read logs
        assert expose(tc, "light.desk_lamp", "control", headers=user).status_code == 403
        assert tc.get("/v1/ha/admin/entities", headers=user).status_code == 403
        assert tc.post("/v1/services/ha/stop", headers=user).status_code == 403
        assert tc.get("/v1/services/ha/logs", headers=user).status_code == 403
        assert tc.get("/v1/system/logs", headers=user).status_code == 403
        assert tc.post("/v1/lights/command", json={"action": "x"}, headers=user).status_code == 403
        assert tc.get("/v1/ha/entities?admin=true", headers=user).status_code == 403
        assert tc.get("/v1/services", headers=user).status_code == 200
        assert tc.get("/v1/services").status_code == 401  # no key at all

        admin = {"X-Admin-Key": ADMIN}
        assert expose(tc, "light.desk_lamp", "control", headers=admin).status_code == 200
        assert tc.get("/v1/services", headers=admin).status_code == 200  # admin key works as the ordinary key
        # admin mode controls hidden entities; plain requests keep the experiment view
        assert tc.post("/v1/ha/entities/switch.fan_plug/on", headers=admin).status_code == 200
        assert tc.post("/v1/ha/entities/switch.fan_plug/on", headers=user).status_code == 404
        assert tc.post("/v1/ha/entities/switch.fan_plug/on?admin=true&admin_key=" + ADMIN).status_code == 200
        assert tc.post("/v1/ha/entities/light.desk_lamp/off", headers=user).status_code == 200


def test_no_admin_key_means_this_pc_only(fake):
    data_dir = tempfile.mkdtemp(prefix="clefserver-ha-")
    with make_client(fake, client=LAN, data_dir=data_dir) as tc:
        wait_connected(tc)
        r = expose(tc, "light.desk_lamp", "control")
        assert r.status_code == 403 and "CLEF_ADMIN_KEY" in r.json()["detail"]["message"]
        assert tc.post("/v1/services/ha/stop").status_code == 403
    with make_client(fake, client=LOCAL, data_dir=data_dir) as tc:
        wait_connected(tc)
        assert expose(tc, "light.desk_lamp", "read").status_code == 200
        # even on this PC, exposure applies unless admin mode is asked for
        assert tc.post("/v1/ha/entities/switch.fan_plug/on").status_code == 404
        assert tc.post("/v1/ha/entities/light.desk_lamp/on").status_code == 403
        assert tc.post("/v1/ha/entities/switch.fan_plug/on?admin=true").status_code == 200


def test_ui_page(tc):
    r = tc.get("/ui/ha")
    assert r.status_code == 200 and "<html" in r.text
