"""Client for the Amaran Desktop app's local WebSocket API (amaran / Sidus Link OpenAPI).

Amaran Desktop owns the Bluetooth link to the lights and exposes a WebSocket on the same
machine. This module keeps one connection open, tracks every light's state, and turns
friendly requests ("key light to 40 %, 5600 K") into protocol commands.

Two wire formats are in use, and the client speaks both:

* **v2** (current Amaran Desktop, default port 33782, path ``/ws``)::

      -> {version: 2, type: "request", client_id, request_id, node_id, action, args, token}
      <- {type: "response", action, node_id, code, data}     code 0 = ok
      <- {type: "event", event, node_id, data}               pushed state changes

* **legacy v0/v1** (older builds, port 12345)::

      -> {version: 1, type: <action>, client_id, node_id, args}
      <- {request: {type: <action>, node_id}, data: {...}}

Units on the wire: intensity is per-mille (0-1000), CCT is Kelvin, hue 0-360, sat 0-100.
This module exposes intensity as a percentage (0-100) everywhere else.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import itertools
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .errors import ClefError, InputError

log = logging.getLogger("clef_server.amaran")

# v0 used different names for two actions.
LEGACY_ALIASES = {"increase_intensity": "increment_intensity", "increase_cct": "increment_cct"}
_FROM_LEGACY = {v: k for k, v in LEGACY_ALIASES.items()}

# Built-in effect ids accepted by ``set_system_effect`` (from Amaran Desktop).
EFFECTS: dict[str, str] = {
    "paparazzi": "Paparazzi", "fireworks": "Fireworks", "fault_bulb": "Fault Bulb",
    "lightning": "Lightning", "tv": "TV", "pulsing": "Pulsing", "strobe": "Strobe",
    "explosion": "Explosion", "club_lights": "Club Lights", "candle": "Candle", "fire": "Fire",
    "welding": "Welding", "cop_car": "Cop Car", "color_chase": "Color Chase",
    "party_lights": "Party Lights", "paparazzi2": "Paparazzi 2", "fireworks2": "Fireworks 2",
    "fault_bulb2": "Fault Bulb 2", "lightning2": "Lightning 2", "tv2": "TV 2",
    "pulsing2": "Pulsing 2", "strobe2": "Strobe 2", "explosion2": "Explosion 2",
    "fire2": "Fire 2", "welding2": "Welding 2", "cop_car2": "Cop Car 2",
    "party_lights2": "Party Lights 2", "one_pixel_chase": "One Pixel Chase",
    "two_pixel_chase": "Two Pixel Chase", "three_pixel_chase": "Three Pixel Chase",
    "pixel_fire": "Pixel Fire", "color_cycle": "Color Cycle", "color_fade": "Color Fade",
    "rainbow": "Rainbow",
}

OK_CODES = (0, 200)


# --------------------------------------------------------------------------- errors


class AmaranUnavailable(ClefError):
    status_code = 503
    code = "amaran_unavailable"


class AmaranTimeout(ClefError):
    status_code = 504
    code = "amaran_timeout"


class AmaranCommandError(ClefError):
    status_code = 502
    code = "amaran_error"

    def __init__(self, message: str, amaran_code: Any = None, data: Any = None) -> None:
        super().__init__(message)
        self.amaran_code = amaran_code
        self.data = data

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = super().to_dict()
        if self.amaran_code is not None:
            out["amaran_code"] = self.amaran_code
        return out


class LightNotFound(ClefError):
    status_code = 404
    code = "light_not_found"


# --------------------------------------------------------------------------- helpers


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "light"


def key_bytes(api_key: str | None) -> tuple[bytes | None, str]:
    """Turn the OpenAPI key into a 32-byte AES-256 key, if it is one.

    Keys issued at tools.sidus.link are base64 of 32 bytes. Returns (key, how) where
    ``how`` is "base64", "raw", "none" or "unusable" (logged once at startup).
    """
    if not api_key:
        return None, "none"
    try:
        raw = base64.b64decode(api_key, validate=True)
        if len(raw) == 32:
            return raw, "base64"
    except (binascii.Error, ValueError):
        pass
    if len(api_key.encode()) == 32:
        return api_key.encode(), "raw"
    return None, "unusable"


def make_token(key: bytes | None) -> str:
    """v2 request token: base64(iv[12] | tag[16] | AES-256-GCM(unix timestamp)).

    Uses the API key as the AES key when there is one, otherwise a random key (which is
    what Amaran Desktop accepts from key-less local clients such as Bitfocus Companion).
    """
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    iv = os.urandom(12)
    sealed = AESGCM(key or os.urandom(32)).encrypt(iv, str(int(time.time())).encode(), None)
    ciphertext, tag = sealed[:-16], sealed[-16:]
    return base64.b64encode(iv + tag + ciphertext).decode()


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _as_list(data: Any) -> list[Any]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("list", "items", "data", "devices", "nodes", "scenes", "presets", "quickshots"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def _pct(permille: Any) -> float | None:
    n = _num(permille)
    return None if n is None else round(n / 10.0, 1)


@dataclass
class Message:
    """A reply or event from Amaran Desktop, normalised across protocol versions."""

    kind: str  # "response" | "event"
    action: str | None  # action name for responses, event name for events
    node_id: str | None
    request_id: str | None
    code: int
    message: str | None
    data: Any
    raw: dict[str, Any]
    shape: str  # "v2" | "legacy"

    @property
    def ok(self) -> bool:
        return self.code in OK_CODES


def normalize(raw: Any) -> Message | None:
    if not isinstance(raw, dict):
        return None
    kind = raw.get("type")
    if kind == "event":
        return Message("event", raw.get("event") or raw.get("action"), raw.get("node_id"), None, 0,
                       None, raw.get("data"), raw, "v2")
    if kind == "response":
        return Message("response", raw.get("action"), raw.get("node_id"), raw.get("request_id"),
                       _int(raw.get("code"), 0), raw.get("message") or raw.get("msg"), raw.get("data"),
                       raw, "v2")
    request = raw.get("request")
    if isinstance(request, dict):  # legacy reply: {request: {type, node_id}, data: {code?, data}}
        action = request.get("type") or request.get("action")
        data, code, message = raw.get("data"), raw.get("code"), raw.get("message") or raw.get("msg")
        if isinstance(data, dict) and ("data" in data or "code" in data):
            code = data.get("code", code)
            message = data.get("message") or data.get("msg") or message
            data = data.get("data")
        return Message("response", _FROM_LEGACY.get(action, action), request.get("node_id") or raw.get("node_id"),
                       request.get("request_id"), _int(code, 0), message, data, raw, "legacy")
    if isinstance(kind, str):  # legacy push or flat reply: {type: <action|event>, node_id, data}
        is_event = kind.endswith("_changed") or kind.startswith("on_")
        return Message("event" if is_event else "response", _FROM_LEGACY.get(kind, kind), raw.get("node_id"),
                       raw.get("request_id"), _int(raw.get("code"), 0), raw.get("message"), raw.get("data"),
                       raw, "legacy")
    return None


@dataclass
class _Pending:
    action: str
    node_id: str | None
    request_id: str
    future: asyncio.Future = field(repr=False)


# --------------------------------------------------------------------------- client


class AmaranClient:
    """One persistent connection to Amaran Desktop, with reconnects and a state cache."""

    def __init__(self, settings: Any) -> None:
        self.urls = [u.strip() for u in settings.amaran_url.split(",") if u.strip()]
        self.protocol_setting = str(settings.amaran_protocol)
        self.timeout = float(settings.amaran_timeout_s)
        self.reconnect_s = float(settings.amaran_reconnect_s)
        self.key, self.key_kind = key_bytes(settings.amaran_api_key)
        self.api_key = settings.amaran_api_key
        self.client_id_setting = settings.amaran_client_id

        self.state = "starting"  # starting | connecting | connected | disconnected | stopped
        self.url: str | None = None
        self.version: int | None = None  # wire version in use
        self.server_versions: Any = None
        self.last_error: str | None = None
        self.connected_since: float | None = None

        self.devices: dict[str, dict[str, Any]] = {}
        self.scenes: dict[str, dict[str, Any]] = {}
        self.all_node_id: str | None = None
        self.presets: list[Any] = []
        self.quickshots: list[Any] = []
        self.states: dict[str, dict[str, Any]] = {}
        self.discovered_at: float | None = None
        self.discovery_error: str | None = None

        self._ws: Any = None
        self._task: asyncio.Task | None = None
        self._pending: list[_Pending] = []
        self._ids = itertools.count(1)
        self._listeners: set[asyncio.Queue] = set()
        self._discover_lock = asyncio.Lock()
        self._warned = False

    # ------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        try:
            import cryptography  # noqa: F401  (v2 request tokens)
            import websockets  # noqa: F401
        except ImportError as exc:
            self.state = "error"
            self.last_error = (f"Python package '{exc.name}' is not installed in ClefServer's .venv. "
                               "Run: .venv\\Scripts\\python -m pip install -e .   (start.cmd now does this for you)")
            log.error("Lights API disabled: %s", self.last_error)
            return
        if self.key_kind == "unusable":
            log.warning("CLEF_AMARAN_API_KEY is not a 32-byte key (or base64 of one); sending it as-is "
                        "where the legacy protocol expects it, random tokens on v2")
        self._task = asyncio.create_task(self._run(), name="amaran-client")

    async def stop(self) -> None:
        self.state = "stopped"
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._fail_pending(AmaranUnavailable("server shutting down"))

    @property
    def connected(self) -> bool:
        return self.state == "connected" and self._ws is not None

    @property
    def client_id(self) -> str:
        if self.client_id_setting:
            return self.client_id_setting
        # The legacy protocol identifies the caller by putting the OpenAPI key in client_id.
        if self.version is not None and self.version < 2 and self.api_key:
            return self.api_key
        return "clefserver"

    async def _run(self) -> None:
        from websockets.asyncio.client import connect

        while True:
            failures: list[str] = []
            for url in self.urls:
                self.state, self.url = "connecting", url
                try:
                    async with connect(url, open_timeout=3, ping_interval=20, ping_timeout=20,
                                       max_size=16 * 1024 * 1024, proxy=None) as ws:
                        self._ws = ws
                        reader = asyncio.create_task(self._reader(ws), name="amaran-reader")
                        try:
                            await self._handshake()
                            self.state, self.connected_since, self.last_error = "connected", time.time(), None
                            self._warned = False
                            log.info("Connected to Amaran Desktop at %s (protocol v%s)", url, self.version)
                            self._broadcast({"type": "status", **self.info()})
                            try:
                                await self.discover()
                            except ClefError as exc:
                                self.discovery_error = exc.message
                                log.warning("Amaran discovery failed: %s", exc.message)
                            await reader
                        finally:
                            reader.cancel()
                    self.last_error = "connection closed by Amaran Desktop"
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - any connect failure just means "retry"
                    self.last_error = f"{type(exc).__name__}: {exc}".strip(": ")
                    failures.append(f"{url} -> {self.last_error}")
                finally:
                    was_connected = self.state == "connected"
                    self._ws = None
                    if self.state != "stopped":
                        self.state = "disconnected"
                    self.connected_since = None
                    self._fail_pending(AmaranUnavailable("lost connection to Amaran Desktop"))
                    if was_connected:
                        log.warning("Disconnected from Amaran Desktop (%s)", self.last_error)
                        self._broadcast({"type": "status", **self.info()})
            if len(failures) > 1:
                self.last_error = "; ".join(failures)
            if not self._warned:
                log.warning("Amaran Desktop not reachable (%s). Retrying every %.0fs; is the app running?",
                            self.last_error, self.reconnect_s)
                self._warned = True
            await asyncio.sleep(self.reconnect_s)

    async def _handshake(self) -> None:
        if self.protocol_setting in ("0", "1", "2"):
            self.version = int(self.protocol_setting)
            return
        self.version = 2  # probe in v2 framing; legacy servers answer in legacy shape or not at all
        try:
            reply = await self._send("get_protocol_versions", None, None, timeout=min(self.timeout, 3.0),
                                     allow_unconnected=True)
        except AmaranTimeout:
            self.version = 1
            log.info("No reply to get_protocol_versions; using the legacy (v1) protocol")
            return
        self.server_versions = reply.data
        if reply.shape == "legacy":
            reported = reply.raw.get("version")
            self.version = reported if reported in (0, 1) else 1
            return
        versions = [v for v in _as_list(reply.data) if isinstance(v, int)] or (
            [v for v in reply.data.get("versions", []) if isinstance(v, int)] if isinstance(reply.data, dict) else [])
        supported = [v for v in versions if v in (0, 1, 2)]
        if supported:
            self.version = max(supported)
        elif isinstance(reply.raw.get("version"), int):
            self.version = reply.raw["version"] if reply.raw["version"] in (0, 1, 2) else 2

    async def _reader(self, ws: Any) -> None:
        async for frame in ws:
            try:
                raw = json.loads(frame)
            except (TypeError, ValueError):
                log.debug("Amaran: ignoring non-JSON frame %r", frame[:200] if isinstance(frame, str) else frame)
                continue
            log.debug("Amaran <- %s", raw)
            for item in raw if isinstance(raw, list) else [raw]:
                msg = normalize(item)
                if msg is not None:
                    self._dispatch(msg)

    # ------------------------------------------------------------- protocol

    def _build(self, action: str, node_id: str | None, args: dict[str, Any] | None, request_id: str) -> dict[str, Any]:
        if (self.version or 2) >= 2:
            msg: dict[str, Any] = {"version": 2, "type": "request", "client_id": self.client_id,
                                   "request_id": request_id, "action": action, "args": args or {},
                                   "token": make_token(self.key)}
        else:
            msg = {"version": self.version, "type": LEGACY_ALIASES.get(action, action) if self.version == 0 else action,
                   "client_id": self.client_id}
            if args:
                msg["args"] = args
        if node_id:
            msg["node_id"] = node_id
        return msg

    def _match(self, msg: Message) -> _Pending | None:
        sender = msg.raw.get("client_id")
        if sender and sender != self.client_id:
            return None  # a reply to some other client of Amaran Desktop
        if msg.request_id:
            for p in self._pending:
                if p.request_id == msg.request_id:
                    return p
        for p in self._pending:
            if p.action == msg.action and (msg.node_id is None or p.node_id is None or p.node_id == msg.node_id):
                return p
        if msg.shape == "legacy":  # a legacy server's reply to our v2 probe
            for p in self._pending:
                if p.action == "get_protocol_versions":
                    return p
        return None

    def _dispatch(self, msg: Message) -> None:
        pending = self._match(msg) if msg.kind == "response" else None
        if pending is not None:
            self._pending.remove(pending)
            if not pending.future.done():
                if msg.ok or pending.action == "get_protocol_versions":
                    pending.future.set_result(msg)
                else:
                    pending.future.set_exception(AmaranCommandError(
                        f"Amaran Desktop rejected {pending.action}: {msg.message or 'code ' + str(msg.code)}",
                        msg.code, msg.data))
        if msg.ok:
            changed = self._absorb(msg.action or "", msg.node_id, msg.data)
            if changed:
                self._broadcast_nodes(changed)

    def _fail_pending(self, exc: Exception) -> None:
        pending, self._pending = self._pending, []
        for p in pending:
            if not p.future.done():
                p.future.set_exception(exc)

    async def _send(self, action: str, node_id: str | None, args: dict[str, Any] | None, *,
                    timeout: float | None = None, allow_unconnected: bool = False) -> Message:
        ws = self._ws
        if ws is None or (not allow_unconnected and self.state != "connected"):
            raise AmaranUnavailable(
                f"not connected to Amaran Desktop ({self.last_error or self.state}); is the app running?")
        request_id = f"clef-{next(self._ids)}"
        payload = self._build(action, node_id, args, request_id)
        pending = _Pending(action, node_id, request_id, asyncio.get_running_loop().create_future())
        self._pending.append(pending)
        wait = timeout or self.timeout
        try:
            log.debug("Amaran -> %s", {k: v for k, v in payload.items() if k != "token"})
            await ws.send(json.dumps(payload))
            return await asyncio.wait_for(pending.future, wait)
        except asyncio.TimeoutError:
            raise AmaranTimeout(f"Amaran Desktop did not answer {action} within {wait:g}s") from None
        except AmaranCommandError:
            raise
        except ClefError:
            raise
        except Exception as exc:  # ConnectionClosed and friends
            raise AmaranUnavailable(f"lost connection to Amaran Desktop: {exc}") from None
        finally:
            if pending in self._pending:
                self._pending.remove(pending)

    async def request(self, action: str, node_id: str | None = None, args: dict[str, Any] | None = None,
                      timeout: float | None = None) -> Message:
        """Send one command and wait for its reply. Updates the state cache on success."""
        reply = await self._send(action, node_id, args, timeout=timeout)
        changed = self._optimistic(action, node_id, args or {}, reply)
        if changed:
            self._broadcast_nodes(changed)
        return reply

    # ------------------------------------------------------------- discovery

    async def discover(self) -> dict[str, Any]:
        """(Re)load lights, scenes, presets and quickshots, then every light's current state."""
        async with self._discover_lock:
            reply = await self.request("get_device_list")
            devices: dict[str, dict[str, Any]] = {}
            all_node = None
            for item in _as_list(reply.data):
                if not isinstance(item, dict):
                    continue
                node_id = str(item.get("node_id") or item.get("id") or "")
                if not node_id:
                    continue
                name = str(item.get("name") or node_id)
                if name.strip().lower() == "all":
                    all_node = node_id
                    continue
                previous = self.devices.get(node_id, {})
                devices[node_id] = {"node_id": node_id, "name": name, "slug": slugify(name), "kind": "light",
                                    "info": item, "config": previous.get("config")}
            self.devices, self.all_node_id = devices, all_node

            scenes: dict[str, dict[str, Any]] = {}
            for item in await self._optional_list("get_scene_list"):
                if isinstance(item, dict) and (item.get("node_id") or item.get("id")):
                    node_id = str(item.get("node_id") or item.get("id"))
                    name = str(item.get("name") or node_id)
                    scenes[node_id] = {"node_id": node_id, "name": name, "slug": slugify(name), "kind": "scene",
                                       "info": item}
            self.scenes = scenes
            self.presets = await self._optional_list("get_preset_list")
            self.quickshots = await self._optional_list("get_quickshot_list")

            await asyncio.gather(*(self.refresh_node(n) for n in self.devices))
            self.discovered_at, self.discovery_error = time.time(), None
            log.info("Amaran: %d light(s), %d scene(s), %d preset(s), %d quickshot(s)",
                     len(self.devices), len(self.scenes), len(self.presets), len(self.quickshots))
            self._broadcast({"type": "discovered", **self.snapshot()})
            return self.snapshot()

    async def _optional_list(self, action: str) -> list[Any]:
        try:
            return _as_list((await self.request(action)).data)
        except (AmaranCommandError, AmaranTimeout) as exc:
            log.debug("Amaran: %s unavailable (%s)", action, exc.message)
            return []

    async def refresh_node(self, node_id: str) -> None:
        """Ask Amaran Desktop for one light's config and current state. Missing actions are skipped."""
        async def one(action: str) -> None:
            try:
                await self.request(action, node_id)
            except (AmaranCommandError, AmaranTimeout) as exc:
                log.debug("Amaran: %s(%s) failed: %s", action, node_id, exc.message)

        await asyncio.gather(*(one(a) for a in ("get_node_config", "get_sleep", "get_intensity", "get_cct")))

    # ------------------------------------------------------------- state cache

    def _absorb(self, name: str, node_id: str | None, data: Any) -> list[str]:
        """Fold a reply/event payload into the state cache. Returns the node ids that changed."""
        if not node_id or data is None:
            return []
        base = re.sub(r"^(get|set|increase|increment|toggle)_|_changed$", "", name)
        if base == "node_config" and isinstance(data, dict):
            target = self.devices.get(node_id)
            if target is not None:
                target["config"] = data
            return [node_id]
        update: dict[str, Any] = {}
        if base == "sleep":
            asleep = data if isinstance(data, bool) else (
                data.get("sleep", data.get("is_sleep")) if isinstance(data, dict) else None)
            if isinstance(asleep, (bool, int)) and not isinstance(asleep, float):
                update["power"] = not bool(asleep)
        elif base == "intensity":
            value = _pct(data if not isinstance(data, dict) else data.get("intensity"))
            if value is not None:
                update["intensity"] = value
        elif isinstance(data, dict):
            if base == "cct" and _num(data.get("cct")) is not None:
                update.update(mode="cct", cct=int(_num(data["cct"])))
            elif base == "hsi" and _num(data.get("hue")) is not None:
                update.update(mode="hsi", hue=_num(data.get("hue")), saturation=_num(data.get("sat", data.get("saturation"))))
            elif base in ("rgb", "color") and data.get("color") is not None:
                update.update(mode="rgb", color=data.get("color"))
            elif base in ("effect", "system_effect") and data.get("effect_type") is not None:
                update.update(mode="effect", effect=data.get("effect_type"))
            if "intensity" in data and _pct(data.get("intensity")) is not None and base in (
                    "cct", "hsi", "rgb", "color", "effect", "system_effect"):
                update["intensity"] = _pct(data["intensity"])
        if not update:
            return []
        return self._apply_update(node_id, update)

    def _apply_update(self, node_id: str, update: dict[str, Any]) -> list[str]:
        nodes = list(self.devices) if node_id == self.all_node_id else [node_id]
        for n in nodes:
            state = self.states.setdefault(n, {})
            state.update(update)
            state["updated_at"] = round(time.time(), 3)
        return nodes

    def _optimistic(self, action: str, node_id: str | None, args: dict[str, Any], reply: Message) -> list[str]:
        """After a successful set_* command, record what we asked for (Amaran's reply may carry no state)."""
        if not node_id or not action.startswith(("set_", "toggle_", "increase_")):
            return []
        if reply.data is not None and self._absorb(action, node_id, reply.data):
            return list(self.devices) if node_id == self.all_node_id else [node_id]
        update: dict[str, Any] = {}
        if "intensity" in args and action != "increase_intensity":
            update["intensity"] = _pct(args["intensity"])
        if action == "set_sleep":
            update["power"] = not bool(args.get("sleep"))
        elif action == "set_cct":
            update.update(mode="cct", cct=args.get("cct"))
        elif action == "set_hsi":
            update.update(mode="hsi", hue=args.get("hue"), saturation=args.get("sat"))
        elif action == "set_color":
            update.update(mode="rgb", color=args.get("color"))
        elif action == "set_system_effect":
            update.update(mode="effect", effect=args.get("effect_type"))
        elif action in ("toggle_sleep", "increase_intensity", "increase_cct"):
            changed = []
            for n in (list(self.devices) if node_id == self.all_node_id else [node_id]):
                state = self.states.setdefault(n, {})
                if action == "toggle_sleep" and "power" in state:
                    state["power"] = not state["power"]
                elif action == "increase_intensity" and state.get("intensity") is not None:
                    state["intensity"] = round(min(100.0, max(0.0, state["intensity"] + args.get("delta", 0) / 10)), 1)
                elif action == "increase_cct" and state.get("cct") is not None:
                    lo, hi = self.cct_range(n) or (None, None)
                    value = state["cct"] + int(args.get("delta", 0))
                    state["cct"] = int(min(hi or value, max(lo or value, value)))
                else:
                    continue
                state["updated_at"] = round(time.time(), 3)
                changed.append(n)
            return changed
        update = {k: v for k, v in update.items() if v is not None}
        return self._apply_update(node_id, update) if update else []

    def cct_range(self, node_id: str) -> tuple[int, int] | None:
        config = (self.devices.get(node_id) or {}).get("config") or {}
        lo, hi = _num(config.get("product_cct_min")), _num(config.get("product_cct_max"))
        return (int(lo), int(hi)) if lo and hi else None

    # ------------------------------------------------------------- views

    def node_view(self, node_id: str) -> dict[str, Any]:
        node = self.devices.get(node_id) or self.scenes.get(node_id)
        if node is None and node_id == self.all_node_id:
            node = {"node_id": node_id, "name": "All", "slug": "all", "kind": "group", "info": {}}
        node = node or {"node_id": node_id, "name": node_id, "slug": node_id, "kind": "unknown", "info": {}}
        view = {"id": node["slug"], "node_id": node_id, "name": node["name"], "kind": node["kind"]}
        if node["kind"] == "light":
            view["state"] = dict(self.states.get(node_id, {}))
            rng = self.cct_range(node_id)
            view["cct_range"] = list(rng) if rng else None
            view["config"] = node.get("config")
        view["info"] = node.get("info")
        return view

    def snapshot(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "lights": [self.node_view(n) for n in self.devices],
            "scenes": [self.node_view(n) for n in self.scenes],
            "all_node_id": self.all_node_id,
            "discovered_at": self.discovered_at,
        }

    def info(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "connected": self.connected,
            "url": self.url,
            "urls": self.urls,
            "protocol": self.version,
            "server_versions": self.server_versions,
            "api_key": self.key_kind if self.api_key else "none",
            "lights": len(self.devices),
            "scenes": len(self.scenes),
            "connected_since": self.connected_since,
            "last_error": self.last_error,
            "discovery_error": self.discovery_error,
        }

    # ------------------------------------------------------------- targets

    def resolve(self, target: str) -> list[str]:
        """Resolve "key-light", "Key Light", a node_id, a scene, "all", or a comma list to node ids."""
        if not self.connected:
            raise AmaranUnavailable(
                f"not connected to Amaran Desktop ({self.last_error or self.state}); is the app running?")
        out: list[str] = []
        for part in (p.strip() for p in target.split(",")):
            if not part:
                continue
            key = part.lower()
            if key in ("all", "*"):
                out.extend([self.all_node_id] if self.all_node_id else list(self.devices))
                continue
            if part in self.devices or part in self.scenes or part == self.all_node_id:
                out.append(part)
                continue
            matches = [n for table in (self.devices, self.scenes) for n, node in table.items()
                       if key in (node["slug"], node["name"].lower()) or slugify(part) == node["slug"]]
            if not matches:
                raise LightNotFound(f"no light or scene called {part!r}; GET /v1/lights lists them")
            if len(matches) > 1:
                raise LightNotFound(f"{part!r} matches several lights ({', '.join(matches)}); use a node_id")
            out.append(matches[0])
        if not out:
            raise LightNotFound("no target given")
        return list(dict.fromkeys(out))

    def expand(self, node_ids: list[str]) -> list[str]:
        """Node ids whose state a caller should see after commanding ``node_ids``."""
        out: list[str] = []
        for n in node_ids:
            out.extend(self.devices if n == self.all_node_id else [n])
        return list(dict.fromkeys(out))

    # ------------------------------------------------------------- high level commands

    async def apply(self, node_id: str, *, power: bool | None = None, intensity: float | None = None,
                    cct: int | None = None, hue: float | None = None, saturation: float | None = None,
                    color: str | None = None, effect: str | None = None, preset: Any = None) -> list[str]:
        """Bring one node to the requested state. Returns the actions sent, in order."""
        sent: list[str] = []

        async def send(action: str, args: dict[str, Any] | None = None) -> None:
            await self.request(action, node_id, args)
            sent.append(action)

        if power is True:
            await send("set_sleep", {"sleep": False})
        permille = None if intensity is None else int(round(intensity * 10))
        if cct is not None:
            rng = self.cct_range(node_id)
            if rng and not rng[0] <= cct <= rng[1]:
                raise InputError(f"cct {cct}K is outside this light's range {rng[0]}-{rng[1]}K")
            await send("set_cct", {"cct": int(cct), **({"intensity": permille} if permille is not None else {})})
        elif hue is not None or saturation is not None:
            state = self.states.get(node_id, {})
            hue = hue if hue is not None else state.get("hue")
            saturation = saturation if saturation is not None else state.get("saturation")
            if permille is None and state.get("intensity") is not None:
                permille = int(round(state["intensity"] * 10))
            if hue is None or saturation is None or permille is None:
                raise InputError("HSI needs hue, saturation and intensity (none are known for this light yet)")
            await send("set_hsi", {"hue": hue, "sat": saturation, "intensity": permille})
        elif color is not None:
            await send("set_color", {"color": "#" + color.lstrip("#").upper(),
                                     **({"intensity": permille} if permille is not None else {})})
        elif effect is not None:
            await send("set_system_effect", {"effect_type": effect,
                                             **({"intensity": permille} if permille is not None else {})})
        elif preset is not None:
            await send("set_preset", {"preset_id": preset})
            if permille is not None:
                await send("set_intensity", {"intensity": permille})
        elif permille is not None:
            await send("set_intensity", {"intensity": permille})
        if power is False:
            await send("set_sleep", {"sleep": True})
        return sent

    # ------------------------------------------------------------- events

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=256)
        self._listeners.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._listeners.discard(queue)

    def _broadcast(self, event: dict[str, Any]) -> None:
        for queue in list(self._listeners):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass  # slow consumer; it will catch up from the next snapshot

    def _broadcast_nodes(self, node_ids: list[str]) -> None:
        if self._listeners:
            for n in dict.fromkeys(node_ids):
                if n in self.devices:
                    self._broadcast({"type": "light", "light": self.node_view(n)})
