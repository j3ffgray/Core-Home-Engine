"""A stand-in for Home Assistant's WebSocket API, for tests and offline UI work.

    python -m tests.fake_ha            # ws://127.0.0.1:8123/api/websocket, token "test-token"

Then start ClefServer with CLEF_HA_URL=http://127.0.0.1:8123 and CLEF_HA_TOKEN=test-token,
and open the console's Home Assistant tab.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import threading
from datetime import datetime, timezone
from typing import Any

from websockets.asyncio.server import serve

TOKEN = "test-token"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _state(entity_id: str, state: str, **attributes: Any) -> dict[str, Any]:
    return {"entity_id": entity_id, "state": state, "attributes": attributes, "last_changed": _now(),
            "last_updated": _now(), "context": {"id": "x"}}


class FakeHA:
    def __init__(self, token: str = TOKEN, *, report_states: bool = True, version: str = "2026.10.1") -> None:
        self.token = token
        self.version = version
        self.report_states = report_states  # False: accept commands but never send state_changed
        self.calls: list[dict[str, Any]] = []
        self.received: list[dict[str, Any]] = []
        self.auth_attempts = 0
        self.subscriptions: dict[Any, int] = {}  # ws -> subscription id
        self.states: dict[str, dict[str, Any]] = {
            "light.desk_lamp": _state("light.desk_lamp", "on", friendly_name="Desk Lamp", brightness=204,
                                      color_mode="brightness", supported_color_modes=["brightness"],
                                      supported_features=32),
            "light.porch": _state("light.porch", "off", friendly_name="Porch", color_mode=None,
                                  supported_color_modes=["onoff"], supported_features=0),
            "light.garage": _state("light.garage", "unavailable", friendly_name="Garage",
                                   supported_color_modes=["brightness"], supported_features=0),
            "switch.fan_plug": _state("switch.fan_plug", "off", friendly_name="Fan Plug"),
            "sensor.temperature": _state("sensor.temperature", "21.5", friendly_name="Temperature",
                                         unit_of_measurement="°C"),
        }
        self.registry = [
            {"entity_id": "light.desk_lamp", "area_id": "office", "entity_category": None},
            {"entity_id": "switch.fan_plug", "area_id": "office", "entity_category": None},
            {"entity_id": "light.porch", "area_id": None, "entity_category": None},
        ]
        self.areas = [{"area_id": "office", "name": "Office"}]
        self.port: int | None = None
        self._server = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------- server

    async def handler(self, ws: Any) -> None:
        if ws.request.path != "/api/websocket":
            await ws.close(code=1008)
            return
        await ws.send(json.dumps({"type": "auth_required", "ha_version": self.version}))
        try:
            auth = json.loads(await ws.recv())
        except Exception:  # noqa: BLE001
            return
        self.auth_attempts += 1
        if auth.get("type") != "auth" or auth.get("access_token") != self.token:
            await ws.send(json.dumps({"type": "auth_invalid", "message": "Invalid access token or password"}))
            await ws.close()
            return
        await ws.send(json.dumps({"type": "auth_ok", "ha_version": self.version}))
        try:
            async for frame in ws:
                msg = json.loads(frame)
                self.received.append(msg)
                await self.handle(ws, msg)
        finally:
            self.subscriptions.pop(ws, None)

    async def handle(self, ws: Any, msg: dict[str, Any]) -> None:
        mid, kind = msg.get("id"), msg.get("type")

        async def result(value: Any = None, error: dict[str, Any] | None = None) -> None:
            reply = {"id": mid, "type": "result", "success": error is None}
            reply["result" if error is None else "error"] = value if error is None else error
            await ws.send(json.dumps(reply))

        if kind == "ping":
            await ws.send(json.dumps({"id": mid, "type": "pong"}))
        elif kind == "subscribe_events":
            self.subscriptions[ws] = mid
            await result()
        elif kind == "get_states":
            await result(list(self.states.values()))
        elif kind == "config/entity_registry/list":
            await result(self.registry)
        elif kind == "config/area_registry/list":
            await result(self.areas)
        elif kind == "call_service":
            self.calls.append(msg)
            error = self.apply(msg)
            if error:
                await result(error={"code": "service_validation_error", "message": error})
                return
            await result({"context": {"id": "y"}})
        else:
            await result(error={"code": "unknown_command", "message": "Unknown command."})

    def apply(self, msg: dict[str, Any]) -> str | None:
        domain, service = msg.get("domain"), msg.get("service")
        data = msg.get("service_data") or {}
        entity_ids = (msg.get("target") or {}).get("entity_id")
        for entity_id in [entity_ids] if isinstance(entity_ids, str) else entity_ids or []:
            st = self.states.get(entity_id)
            if st is None or entity_id.split(".")[0] != domain:
                return f"Referenced entities {entity_id} are missing or not currently available"
            old = copy.deepcopy(st)
            attrs = st["attributes"]
            on = st["state"] == "on"
            if service == "toggle":
                service = "turn_off" if on else "turn_on"
            if service == "turn_off":
                st["state"] = "off"
                attrs.pop("brightness", None) if domain == "light" else None
            elif service == "turn_on":
                st["state"] = "on"
                if domain == "light" and attrs.get("supported_color_modes") != ["onoff"]:
                    level = attrs.get("brightness") or 255
                    if "brightness_pct" in data:
                        level = round(float(data["brightness_pct"]) * 255 / 100)
                    if "brightness_step_pct" in data:
                        level = round((level if on else 0) + float(data["brightness_step_pct"]) * 255 / 100)
                    level = max(0, min(255, level))
                    if level == 0:
                        st["state"] = "off"
                        attrs.pop("brightness", None)
                    else:
                        attrs["brightness"] = level
            else:
                return f"Service {domain}.{service} not found"
            st["last_changed"] = st["last_updated"] = _now()
            if self.report_states:
                asyncio.get_running_loop().create_task(self.push_change(entity_id, old, copy.deepcopy(st)))
        return None

    async def push_change(self, entity_id: str, old: dict[str, Any] | None, new: dict[str, Any] | None) -> None:
        for ws, sub in list(self.subscriptions.items()):
            event = {"id": sub, "type": "event", "event": {"event_type": "state_changed",
                                                           "data": {"entity_id": entity_id, "old_state": old,
                                                                    "new_state": new}}}
            try:
                await ws.send(json.dumps(event))
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------- test helpers

    def external_change(self, entity_id: str, state: str | None, **attributes: Any) -> None:
        """Simulate a wall switch or the HA app changing an entity (None removes it). Thread-safe."""
        assert self._loop is not None

        def change() -> None:
            old = copy.deepcopy(self.states.get(entity_id))
            if state is None:
                self.states.pop(entity_id, None)
                new = None
            else:
                st = self.states.setdefault(entity_id, _state(entity_id, state))
                st["state"] = state
                st["attributes"].update(attributes)
                new = copy.deepcopy(st)
            self._loop.create_task(self.push_change(entity_id, old, new))

        self._loop.call_soon_threadsafe(change)

    def start_in_thread(self, port: int = 0) -> int:
        ready = threading.Event()

        async def main() -> None:
            self._loop = asyncio.get_running_loop()
            self._server = await serve(self.handler, "127.0.0.1", port)
            self.port = self._server.sockets[0].getsockname()[1]
            ready.set()
            await self._server.serve_forever()

        self._thread = threading.Thread(target=lambda: asyncio.run(main()), daemon=True)
        self._thread.start()
        ready.wait(5)
        return self.port  # type: ignore[return-value]

    def stop(self) -> None:
        if self._loop and self._server and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._server.close)
            except RuntimeError:  # already stopped
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Fake Home Assistant WebSocket API")
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument("--token", default=TOKEN)
    args = parser.parse_args()
    fake = FakeHA(token=args.token)

    async def run() -> None:
        fake._loop = asyncio.get_running_loop()
        async with serve(fake.handler, "127.0.0.1", args.port):
            print(f"fake Home Assistant on ws://127.0.0.1:{args.port}/api/websocket (token {args.token!r})")
            await asyncio.Future()

    asyncio.run(run())


if __name__ == "__main__":
    main()
