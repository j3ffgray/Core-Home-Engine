"""A stand-in for the Amaran Desktop app's WebSocket API, for tests and offline UI work.

    python -m tests.fake_amaran            # v2 on ws://127.0.0.1:33782/ws
    python -m tests.fake_amaran --legacy   # v1 on ws://127.0.0.1:12345

Then start ClefServer as usual and open /lights.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import threading
import time
from typing import Any

from websockets.asyncio.server import serve


class FakeAmaran:
    def __init__(self, legacy: bool = False, key: bytes | None = None, all_node: bool = True) -> None:
        self.legacy = legacy
        self.key = key  # when set, v2 tokens must decrypt with this key
        self.all_node = all_node
        self.clients: set[Any] = set()
        self.received: list[dict[str, Any]] = []
        self.lights: dict[str, dict[str, Any]] = {
            "A1": {"name": "Key Light", "sleep": False, "intensity": 800, "cct": 5600, "range": (2700, 6500)},
            "B2": {"name": "Fill Light", "sleep": True, "intensity": 300, "cct": 3200, "range": (2500, 7500)},
        }
        self.port: int | None = None
        self._server = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------- server

    async def handler(self, ws: Any) -> None:
        self.clients.add(ws)
        try:
            async for frame in ws:
                msg = json.loads(frame)
                self.received.append(msg)
                reply = self.handle(msg)
                if reply is not None:
                    await ws.send(json.dumps(reply))
        finally:
            self.clients.discard(ws)

    async def push(self, event: dict[str, Any]) -> None:
        for ws in list(self.clients):
            try:
                await ws.send(json.dumps(event))
            except Exception:  # noqa: BLE001
                pass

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
        if self._loop and self._server:
            self._loop.call_soon_threadsafe(self._server.close)

    def emit(self, event: dict[str, Any]) -> None:
        """Push an unsolicited event from another thread (e.g. a test)."""
        assert self._loop is not None
        asyncio.run_coroutine_threadsafe(self.push(event), self._loop).result(5)

    # ------------------------------------------------------------- protocol

    def _check_token(self, msg: dict[str, Any]) -> bool:
        if self.key is None:
            return True
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        try:
            blob = base64.b64decode(msg["token"])
            iv, tag, ct = blob[:12], blob[12:28], blob[28:]
            stamp = int(AESGCM(self.key).decrypt(iv, ct + tag, None))
            return abs(stamp - time.time()) < 60
        except Exception:  # noqa: BLE001
            return False

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        if self.legacy:
            if msg.get("type") == "request":
                return None  # legacy builds ignore v2 framing
            action, node = msg.get("type"), msg.get("node_id")
            code, data = self.run(action, node, msg.get("args") or {})
            return {"request": {"type": action, "node_id": node}, "data": {"code": code, "data": data}}
        action, node = msg.get("action"), msg.get("node_id")
        base = {"type": "response", "version": 2, "client_id": msg.get("client_id"),
                "request_id": msg.get("request_id"), "action": action, "node_id": node}
        if not self._check_token(msg):
            return {**base, "code": 401, "message": "invalid token", "data": None}
        code, data = self.run(action, node, msg.get("args") or {})
        return {**base, "code": code, "message": "ok" if code == 0 else "error", "data": data}

    def _targets(self, node: str | None) -> list[str]:
        if node == "ALL":
            return list(self.lights)
        if node == "S1":
            return ["A1"]
        return [node] if node in self.lights else []

    def run(self, action: str | None, node: str | None, args: dict[str, Any]) -> tuple[int, Any]:
        if action == "get_protocol_versions":
            return 0, [0, 1, 2]
        if action == "get_device_list":
            items = [{"node_id": n, "name": l["name"], "product": "amaran 200x S"} for n, l in self.lights.items()]
            return 0, ([{"node_id": "ALL", "name": "All"}] if self.all_node else []) + items
        if action == "get_scene_list":
            return 0, [{"node_id": "S1", "name": "Interview"}]
        if action == "get_preset_list":
            return 0, [{"id": 7, "name": "Warm key"}]
        if action == "get_quickshot_list":
            return 0, [{"id": "q1", "name": "Bright"}]
        if action == "set_quickshot":
            return 0, None
        targets = self._targets(node)
        if not targets:
            return 404, f"unknown node {node}"
        light = self.lights[targets[0]]
        if action == "get_node_config":
            return 0, {"product_cct_min": light["range"][0], "product_cct_max": light["range"][1]}
        if action == "get_sleep":
            return 0, light["sleep"]
        if action == "get_intensity":
            return 0, light["intensity"]
        if action == "get_cct":
            return 0, {"cct": light["cct"], "intensity": light["intensity"]}
        for t in targets:
            l = self.lights[t]
            if action == "set_sleep":
                l["sleep"] = bool(args["sleep"])
            elif action == "toggle_sleep":
                l["sleep"] = not l["sleep"]
            elif action == "set_intensity":
                l["intensity"] = int(args["intensity"])
            elif action in ("increase_intensity", "increment_intensity"):
                l["intensity"] = max(0, min(1000, l["intensity"] + int(args["delta"])))
            elif action in ("increase_cct", "increment_cct"):
                l["cct"] += int(args["delta"])
            elif action == "set_cct":
                l["cct"] = int(args["cct"])
                l["intensity"] = int(args.get("intensity", l["intensity"]))
            elif action in ("set_hsi", "set_color", "set_system_effect", "set_preset"):
                l["mode"] = action
                l["intensity"] = int(args.get("intensity", l["intensity"]))
            else:
                return 400, f"unsupported action {action}"
        # Replies to set_* carry no state, like the real app often does; state arrives via get_*/events.
        return 0, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--legacy", action="store_true", help="speak the old v1 protocol on port 12345")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    fake = FakeAmaran(legacy=args.legacy)
    port = args.port or (12345 if args.legacy else 33782)

    async def run() -> None:
        path = "" if args.legacy else "/ws"
        async with serve(fake.handler, "127.0.0.1", port):
            print(f"Fake Amaran Desktop ({'v1' if args.legacy else 'v2'}) on ws://127.0.0.1:{port}{path}")
            await asyncio.Future()

    asyncio.run(run())


if __name__ == "__main__":
    main()
