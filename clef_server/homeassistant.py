"""Client for a Home Assistant instance's WebSocket API, plus the exposure list.

ClefServer keeps one connection to Home Assistant open (reconnecting on its own when HA
restarts), loads every ``light.*`` and ``switch.*`` entity, and follows ``state_changed``
events so its cache matches what HA shows, including changes made from wall switches or the
HA app. Commands go out as ``call_service``.

Wire protocol (https://developers.home-assistant.io/docs/api/websocket)::

    <- {type: "auth_required", ha_version}
    -> {type: "auth", access_token}
    <- {type: "auth_ok", ha_version}  |  {type: "auth_invalid", message}
    -> {id, type: "subscribe_events", event_type: "state_changed"}
    -> {id, type: "get_states"}
    -> {id, type: "call_service", domain, service, service_data, target: {entity_id}}
    <- {id, type: "result", success, result | error: {code, message}}
    <- {id, type: "event", event: {event_type, data: {entity_id, old_state, new_state}}}

A rejected token is not retried: Home Assistant bans addresses after repeated failed logins,
so the client stops and waits for the token to be fixed and the service restarted.

**Exposure.** Every entity is ``hidden`` (the default for anything newly discovered),
``read`` (experiments can see its state) or ``control`` (they can also change it), and can
have a short alias. Both live in ``<data_dir>/homeassistant.json``. Admin callers see and
control everything regardless.

Brightness is a percentage (0-100) everywhere outside this module's wire calls.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import re
import ssl
import time
from pathlib import Path
from typing import Any

from .errors import ClefError, InputError

log = logging.getLogger("clef_server.homeassistant")

DOMAINS = ("light", "switch")  # what is discovered; add more here (and to the API) later
EXPOSURES = ("hidden", "read", "control")
ALIAS_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
ENTITY_RE = re.compile(r"^[a-z_]+\.[a-z0-9_]+$")

# light supported_features bits (homeassistant.components.light.LightEntityFeature)
FEATURE_TRANSITION = 32
LEGACY_SUPPORT_BRIGHTNESS = 1
NO_BRIGHTNESS_MODES = {"onoff", "unknown"}


# --------------------------------------------------------------------------- errors


class HAUnavailable(ClefError):
    status_code = 503
    code = "ha_unavailable"


class HATimeout(ClefError):
    status_code = 504
    code = "ha_timeout"


class HACommandError(ClefError):
    status_code = 502
    code = "ha_error"

    def __init__(self, message: str, ha_code: Any = None) -> None:
        super().__init__(message)
        self.ha_code = ha_code

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = super().to_dict()
        if self.ha_code is not None:
            out["ha_code"] = self.ha_code
        return out


class EntityNotFound(ClefError):
    status_code = 404
    code = "entity_not_found"


class EntityReadOnly(ClefError):
    status_code = 403
    code = "entity_read_only"


class EntityUnavailable(ClefError):
    status_code = 503
    code = "entity_unavailable"


class _AuthFailed(Exception):
    pass


# --------------------------------------------------------------------------- helpers


def websocket_url(url: str) -> str:
    """``http://ha.local:8123`` -> ``ws://ha.local:8123/api/websocket`` (https -> wss)."""
    url = url.strip().rstrip("/")
    if url.startswith("http://"):
        url = "ws://" + url[len("http://"):]
    elif url.startswith("https://"):
        url = "wss://" + url[len("https://"):]
    elif not url.startswith(("ws://", "wss://")):
        url = "ws://" + url
    if not url.endswith("/api/websocket"):
        url += "/api/websocket"
    return url


def _pct(brightness: Any) -> float | None:
    if isinstance(brightness, bool) or not isinstance(brightness, (int, float)):
        return None
    return round(max(0.0, min(255.0, float(brightness))) / 255.0 * 100.0, 1)


def capabilities(domain: str, attributes: dict[str, Any]) -> dict[str, bool]:
    if domain != "light":
        return {"brightness": False, "transition": False}
    features = attributes.get("supported_features") or 0
    features = features if isinstance(features, int) else 0
    modes = attributes.get("supported_color_modes")
    if isinstance(modes, list) and modes:
        brightness = any(m not in NO_BRIGHTNESS_MODES for m in modes)
    else:  # integrations that predate color modes
        brightness = bool(features & LEGACY_SUPPORT_BRIGHTNESS) or "brightness" in attributes
    return {"brightness": brightness, "transition": bool(features & FEATURE_TRANSITION)}


# --------------------------------------------------------------------------- exposure list


class ExposureStore:
    """Which entities experiments may see or control, and their aliases (a small JSON file)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log.warning("ignoring unreadable %s: %s", self.path, exc)
            return
        entries = data.get("entities", {}) if isinstance(data, dict) else {}
        for entity_id, entry in entries.items():
            if not isinstance(entry, dict):
                continue
            exposure = entry.get("exposure") if entry.get("exposure") in EXPOSURES else "hidden"
            alias = entry.get("alias") if isinstance(entry.get("alias"), str) and ALIAS_RE.match(entry["alias"]) else None
            self.entries[entity_id] = {"exposure": exposure, "alias": alias}

    def save(self) -> None:
        payload = {"entities": {k: v for k, v in sorted(self.entries.items())
                                if v["exposure"] != "hidden" or v["alias"]},
                   "updated_at": time.time()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def exposure(self, entity_id: str) -> str:
        return self.entries.get(entity_id, {}).get("exposure", "hidden")

    def alias(self, entity_id: str) -> str | None:
        return self.entries.get(entity_id, {}).get("alias")

    def by_alias(self, alias: str) -> str | None:
        alias = alias.lower()
        return next((e for e, v in self.entries.items() if v.get("alias") == alias), None)

    def update(self, entity_id: str, *, exposure: str | None = None, alias: Any = ...) -> dict[str, Any]:
        """Change one entity's exposure and/or alias (``alias=None`` or ``""`` clears it)."""
        if not ENTITY_RE.match(entity_id) or entity_id.split(".", 1)[0] not in DOMAINS:
            raise InputError(f"{entity_id!r} is not a {' or '.join(DOMAINS)} entity id")
        entry = dict(self.entries.get(entity_id, {"exposure": "hidden", "alias": None}))
        if exposure is not None:
            if exposure not in EXPOSURES:
                raise InputError(f"exposure must be one of {', '.join(EXPOSURES)}")
            entry["exposure"] = exposure
        if alias is not ...:
            alias = (alias or "").strip().lower() or None
            if alias is not None:
                if not ALIAS_RE.match(alias):
                    raise InputError("an alias is 1-64 characters: lowercase letters, digits, - and _, "
                                     "starting with a letter or digit")
                owner = self.by_alias(alias)
                if owner and owner != entity_id:
                    raise InputError(f"alias {alias!r} already belongs to {owner}")
            entry["alias"] = alias
        self.entries[entity_id] = entry
        self.save()
        return entry


# --------------------------------------------------------------------------- client


class HomeAssistantClient:
    def __init__(self, settings: Any) -> None:
        self.http_url = settings.ha_url
        self.url = websocket_url(settings.ha_url) if settings.ha_url else None
        self.token = settings.ha_token
        self.verify_ssl = bool(settings.ha_verify_ssl)
        self.timeout = float(settings.ha_timeout_s)
        self.reconnect_s = float(settings.ha_reconnect_s)
        self.confirm_s = float(settings.ha_confirm_s)
        self.exposure = ExposureStore(Path(settings.data_dir) / "homeassistant.json")

        # starting | unconfigured | connecting | connected | disconnected | auth_failed | stopped | error
        self.state = "starting"
        self.ha_version: str | None = None
        self.last_error: str | None = None
        self.connected_since: float | None = None
        self.discovered_at: float | None = None

        self.entities: dict[str, dict[str, Any]] = {}  # entity_id -> HA state object
        self.registry: dict[str, dict[str, Any]] = {}  # entity_id -> entity registry entry
        self.areas: dict[str, str] = {}  # area_id -> name

        self._ws: Any = None
        self._task: asyncio.Task | None = None
        self._ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future] = {}
        self._events_id: int | None = None
        self._versions: dict[str, int] = {}
        self._waiters: dict[str, list[asyncio.Future]] = {}  # entity_id -> futures resolved on its next change
        self._listeners: dict[asyncio.Queue, bool] = {}  # queue -> admin?
        self._warned = False

    # ------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        if not self.url or not self.token:
            self.state = "unconfigured"
            missing = " and ".join(n for n, v in (("CLEF_HA_URL", self.url), ("CLEF_HA_TOKEN", self.token)) if not v)
            self.last_error = f"set {missing} in .env, then restart this service"
            log.warning("Home Assistant is not configured: %s", self.last_error)
            return
        try:
            import websockets  # noqa: F401
        except ImportError:
            self.state, self.last_error = "error", "Python package 'websockets' is not installed"
            return
        self._task = asyncio.create_task(self._run(), name="ha-client")

    async def stop(self) -> None:
        self.state = "stopped"
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._fail_pending(HAUnavailable("server shutting down"))

    @property
    def connected(self) -> bool:
        return self.state == "connected" and self._ws is not None

    def _ssl(self) -> ssl.SSLContext | None:
        if not self.url or not self.url.startswith("wss://"):
            return None
        ctx = ssl.create_default_context()
        if not self.verify_ssl:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        return ctx

    async def _run(self) -> None:
        from websockets.asyncio.client import connect

        while True:
            self.state = "connecting"
            try:
                async with connect(self.url, open_timeout=self.timeout, ping_interval=20, ping_timeout=20,
                                   max_size=64 * 1024 * 1024, proxy=None, ssl=self._ssl()) as ws:
                    await self._authenticate(ws)
                    self._ws = ws
                    reader = asyncio.create_task(self._reader(ws), name="ha-reader")
                    try:
                        self.state, self.connected_since, self.last_error = "connected", time.time(), None
                        self._warned = False
                        log.info("Connected to Home Assistant %s at %s", self.ha_version, self.url)
                        sub_id = next(self._ids)
                        self._events_id = sub_id
                        await self._call({"type": "subscribe_events", "event_type": "state_changed"}, msg_id=sub_id)
                        await self.discover()
                        await reader
                    finally:
                        reader.cancel()
                self.last_error = "connection closed by Home Assistant"
            except asyncio.CancelledError:
                raise
            except _AuthFailed as exc:
                self.state, self.last_error = "auth_failed", str(exc)
                self._ws = None
                log.error("Home Assistant rejected the access token (%s). Not retrying, so HA doesn't ban this "
                          "address; fix CLEF_HA_TOKEN and restart the service.", exc)
                self._broadcast({"type": "status", **self.info()})
                return
            except Exception as exc:  # noqa: BLE001 - any connect failure just means "retry"
                self.last_error = f"{type(exc).__name__}: {exc}".strip(": ")
            finally:
                was_connected = self.state == "connected"
                self._ws = None
                if self.state not in ("stopped", "auth_failed"):
                    self.state = "disconnected"
                self.connected_since = None
                self._fail_pending(HAUnavailable("lost connection to Home Assistant"))
                if was_connected:
                    log.warning("Disconnected from Home Assistant (%s)", self.last_error)
                    self._broadcast({"type": "status", **self.info()})
            if not self._warned:
                log.warning("Home Assistant not reachable at %s (%s). Retrying every %gs.",
                            self.url, self.last_error, self.reconnect_s)
                self._warned = True
            await asyncio.sleep(self.reconnect_s)

    async def _authenticate(self, ws: Any) -> None:
        async def recv() -> dict[str, Any]:
            raw = json.loads(await asyncio.wait_for(ws.recv(), self.timeout))
            return raw if isinstance(raw, dict) else {}

        hello = await recv()
        if hello.get("type") == "auth_required":
            await ws.send(json.dumps({"type": "auth", "access_token": self.token}))
            hello = await recv()
        if hello.get("type") == "auth_invalid":
            raise _AuthFailed(hello.get("message") or "invalid access token")
        if hello.get("type") != "auth_ok":
            raise ConnectionError(f"unexpected message during login: {hello.get('type')!r}")
        self.ha_version = hello.get("ha_version")

    async def _reader(self, ws: Any) -> None:
        async for frame in ws:
            try:
                raw = json.loads(frame)
            except (TypeError, ValueError):
                continue
            for msg in raw if isinstance(raw, list) else [raw]:
                if isinstance(msg, dict):
                    self._dispatch(msg)

    def _dispatch(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind in ("result", "pong"):
            future = self._pending.pop(msg.get("id"), None)
            if future is None or future.done():
                return
            if kind == "pong" or msg.get("success"):
                future.set_result(msg.get("result"))
            else:
                error = msg.get("error") or {}
                future.set_exception(HACommandError(
                    f"Home Assistant refused: {error.get('message') or error.get('code') or 'unknown error'}",
                    error.get("code")))
        elif kind == "event" and msg.get("id") == self._events_id:
            event = msg.get("event") or {}
            if event.get("event_type") == "state_changed":
                self._on_state_changed(event.get("data") or {})

    def _fail_pending(self, exc: Exception) -> None:
        pending, self._pending = self._pending, {}
        for future in pending.values():
            if not future.done():
                future.set_exception(exc)

    async def _call(self, payload: dict[str, Any], *, msg_id: int | None = None, timeout: float | None = None) -> Any:
        ws = self._ws
        if ws is None:
            raise HAUnavailable(f"not connected to Home Assistant ({self.last_error or self.state})")
        msg_id = msg_id if msg_id is not None else next(self._ids)
        future = asyncio.get_running_loop().create_future()
        self._pending[msg_id] = future
        wait = timeout or self.timeout
        try:
            log.debug("HA -> %s", payload)
            await ws.send(json.dumps({"id": msg_id, **payload}))
            return await asyncio.wait_for(future, wait)
        except asyncio.TimeoutError:
            raise HATimeout(f"Home Assistant did not answer {payload.get('type')} within {wait:g}s") from None
        except ClefError:
            raise
        except Exception as exc:  # ConnectionClosed and friends
            raise HAUnavailable(f"lost connection to Home Assistant: {exc}") from None
        finally:
            self._pending.pop(msg_id, None)

    # ------------------------------------------------------------- discovery and state

    async def discover(self) -> dict[str, Any]:
        """(Re)load every light and switch, plus area names from the registries when the token may read them."""
        states = await self._call({"type": "get_states"})
        entities = {s["entity_id"]: s for s in states or []
                    if isinstance(s, dict) and str(s.get("entity_id", "")).split(".", 1)[0] in DOMAINS}
        self.entities = entities
        for entity_id in entities:
            self._bump(entity_id)
        try:
            registry = await self._call({"type": "config/entity_registry/list"})
            self.registry = {e["entity_id"]: e for e in registry or []
                             if isinstance(e, dict) and e.get("entity_id") in entities}
            areas = await self._call({"type": "config/area_registry/list"})
            self.areas = {a["area_id"]: a.get("name") or a["area_id"] for a in areas or []
                          if isinstance(a, dict) and a.get("area_id")}
        except (HACommandError, HATimeout) as exc:  # non-admin HA users can't read the registries
            log.debug("Home Assistant registries unavailable: %s", exc.message)
        self.discovered_at = time.time()
        counts = self.counts()
        log.info("Home Assistant: %d light(s), %d switch(es); %d exposed", counts["light"], counts["switch"],
                 counts["read"] + counts["control"])
        self._broadcast({"type": "discovered"})
        return counts

    def _on_state_changed(self, data: dict[str, Any]) -> None:
        entity_id = str(data.get("entity_id") or "")
        if entity_id.split(".", 1)[0] not in DOMAINS:
            return
        new_state = data.get("new_state")
        if new_state is None:
            self.entities.pop(entity_id, None)
            self._broadcast({"type": "removed", "entity_id": entity_id}, entity_id=entity_id)
        else:
            self.entities[entity_id] = new_state
            self._broadcast_entity(entity_id)
        self._bump(entity_id)

    def _bump(self, entity_id: str) -> None:
        self._versions[entity_id] = self._versions.get(entity_id, 0) + 1
        for future in self._waiters.pop(entity_id, []):
            if not future.done():
                future.set_result(True)

    async def _wait_for_change(self, entity_id: str, version: int) -> bool:
        """True once HA has reported a new state for ``entity_id`` since ``version`` (within confirm_s)."""
        if self._versions.get(entity_id, 0) != version:
            return True
        if self.confirm_s <= 0:
            return False
        future = asyncio.get_running_loop().create_future()
        self._waiters.setdefault(entity_id, []).append(future)
        try:
            return await asyncio.wait_for(future, self.confirm_s)
        except asyncio.TimeoutError:
            return False
        finally:
            waiters = self._waiters.get(entity_id)
            if waiters and future in waiters:
                waiters.remove(future)

    def counts(self) -> dict[str, int]:
        out = {d: 0 for d in DOMAINS} | {e: 0 for e in EXPOSURES}
        for entity_id in self.entities:
            out[entity_id.split(".", 1)[0]] += 1
            out[self.exposure.exposure(entity_id)] += 1
        return out

    # ------------------------------------------------------------- views

    def visible(self, entity_id: str, admin: bool) -> bool:
        return admin or self.exposure.exposure(entity_id) != "hidden"

    def view(self, entity_id: str) -> dict[str, Any]:
        st = self.entities.get(entity_id)
        alias = self.exposure.alias(entity_id)
        domain = entity_id.split(".", 1)[0]
        out: dict[str, Any] = {"id": alias or entity_id, "entity_id": entity_id, "alias": alias, "domain": domain,
                               "exposure": self.exposure.exposure(entity_id)}
        if st is None:
            out.update(name=entity_id, missing=True, available=False, state=None, capabilities=None)
            return out
        attrs = st.get("attributes") or {}
        raw = st.get("state")
        caps = capabilities(domain, attrs)
        reg = self.registry.get(entity_id) or {}
        power = True if raw == "on" else False if raw == "off" else None
        brightness = None
        if caps["brightness"]:
            brightness = _pct(attrs.get("brightness")) if power else (0.0 if power is False else None)
        out.update(
            name=attrs.get("friendly_name") or entity_id,
            available=raw not in ("unavailable",),
            state={"power": power, "brightness": brightness, "raw": raw},
            capabilities=caps,
            area=self.areas.get(reg.get("area_id")) if reg.get("area_id") else None,
            entity_category=reg.get("entity_category"),
            last_changed=st.get("last_changed"),
            last_updated=st.get("last_updated"),
        )
        return out

    def listing(self, admin: bool) -> list[dict[str, Any]]:
        ids = [e for e in sorted(self.entities) if self.visible(e, admin)]
        if admin:  # entities with saved settings that HA doesn't currently report
            ids += [e for e in sorted(self.exposure.entries) if e not in self.entities]
        return [self.view(e) for e in ids]

    def snapshot(self, admin: bool) -> dict[str, Any]:
        return {"connected": self.connected, "entities": self.listing(admin), "discovered_at": self.discovered_at}

    def info(self) -> dict[str, Any]:
        counts = self.counts()
        return {
            "state": self.state,
            "connected": self.connected,
            "url": self.url,
            "ha_version": self.ha_version,
            "token": "set" if self.token else "missing",
            "verify_ssl": self.verify_ssl,
            "lights": counts["light"],
            "switches": counts["switch"],
            "exposed_read": counts["read"],
            "exposed_control": counts["control"],
            "connected_since": self.connected_since,
            "discovered_at": self.discovered_at,
            "last_error": self.last_error,
            "exposure_file": str(self.exposure.path.resolve()),
        }

    # ------------------------------------------------------------- targets

    def resolve(self, target: str, *, admin: bool, control: bool) -> list[str]:
        """Resolve an entity_id, alias, or comma list to entity ids the caller may use.

        Hidden entities look exactly like missing ones to non-admin callers.
        """
        if control and not self.connected:
            raise HAUnavailable(f"not connected to Home Assistant ({self.last_error or self.state})")
        out: list[str] = []
        for part in (p.strip() for p in target.split(",")):
            if not part:
                continue
            entity_id = part.lower() if part.lower() in self.entities else self.exposure.by_alias(part)
            if entity_id is None and admin and part.lower() in self.exposure.entries:
                entity_id = part.lower()
            if entity_id is None or not self.visible(entity_id, admin):
                what = "light or switch" if admin else "exposed light or switch"
                raise EntityNotFound(f"no {what} called {part!r}; GET /v1/ha/entities lists them")
            out.append(entity_id)
        if not out:
            raise EntityNotFound("no target given")
        out = list(dict.fromkeys(out))
        if control and not admin:
            read_only = [e for e in out if self.exposure.exposure(e) == "read"]
            if read_only:
                raise EntityReadOnly(f"{', '.join(read_only)} {'is' if len(read_only) == 1 else 'are'} exposed "
                                     "read-only; ask for control in the console")
        return out

    # ------------------------------------------------------------- commands

    def _usable(self, entity_id: str) -> tuple[str, dict[str, bool]]:
        st = self.entities.get(entity_id)
        if st is None:
            raise EntityNotFound(f"Home Assistant doesn't currently report {entity_id}")
        if st.get("state") == "unavailable":
            raise EntityUnavailable(f"{entity_id} is unavailable in Home Assistant")
        domain = entity_id.split(".", 1)[0]
        return domain, capabilities(domain, st.get("attributes") or {})

    async def _service(self, entity_id: str, domain: str, service: str, data: dict[str, Any]) -> bool:
        version = self._versions.get(entity_id, 0)
        await self._call({"type": "call_service", "domain": domain, "service": service, "service_data": data,
                          "target": {"entity_id": entity_id}})
        return await self._wait_for_change(entity_id, version)

    async def apply(self, entity_id: str, *, power: bool | None = None, brightness: float | None = None,
                    transition: float | None = None) -> dict[str, Any]:
        """Bring one entity to the requested state. Returns {entity_id, service, confirmed, ignored}."""
        domain, caps = self._usable(entity_id)
        ignored: list[str] = []
        if brightness is not None and not caps["brightness"]:
            raise InputError(f"{entity_id} is on/off only; it has no brightness")
        if (power is False and brightness) or (power is True and brightness == 0):
            raise InputError("power and brightness contradict each other (brightness 0 means off)")
        data: dict[str, Any] = {}
        if transition is not None:
            if caps["transition"]:
                data["transition"] = transition
            else:
                ignored.append("transition")
        off = power is False or brightness == 0
        if off:
            service = "turn_off"
        else:
            service = "turn_on"
            if brightness is not None:
                data["brightness_pct"] = brightness
        confirmed = await self._service(entity_id, domain, service, data)
        return {"entity_id": entity_id, "service": f"{domain}.{service}", "confirmed": confirmed, "ignored": ignored}

    async def toggle(self, entity_id: str, transition: float | None = None) -> dict[str, Any]:
        domain, caps = self._usable(entity_id)
        data, ignored = {}, []
        if transition is not None:
            if caps["transition"]:
                data["transition"] = transition
            else:
                ignored.append("transition")
        confirmed = await self._service(entity_id, domain, "toggle", data)
        return {"entity_id": entity_id, "service": f"{domain}.toggle", "confirmed": confirmed, "ignored": ignored}

    async def adjust(self, entity_id: str, brightness: float, transition: float | None = None) -> dict[str, Any]:
        domain, caps = self._usable(entity_id)
        if not caps["brightness"]:
            raise InputError(f"{entity_id} is on/off only; it has no brightness")
        data: dict[str, Any] = {"brightness_step_pct": brightness}
        ignored = []
        if transition is not None:
            if caps["transition"]:
                data["transition"] = transition
            else:
                ignored.append("transition")
        confirmed = await self._service(entity_id, domain, "turn_on", data)
        return {"entity_id": entity_id, "service": f"{domain}.turn_on", "confirmed": confirmed, "ignored": ignored}

    # ------------------------------------------------------------- exposure

    def set_exposure(self, entity_id: str, *, exposure: str | None = None, alias: Any = ...) -> dict[str, Any]:
        entity_id = entity_id.strip().lower()
        before = self.exposure.exposure(entity_id)
        self.exposure.update(entity_id, exposure=exposure, alias=alias)
        after = self.exposure.exposure(entity_id)
        log.info("Home Assistant: %s is now %s%s", entity_id, after,
                 f" (alias {self.exposure.alias(entity_id)})" if self.exposure.alias(entity_id) else "")
        view = self.view(entity_id)
        for queue, admin in list(self._listeners.items()):
            if admin or after != "hidden":
                event = {"type": "entity", "entity": view}
            elif before != "hidden":
                event = {"type": "removed", "entity_id": entity_id}
            else:
                continue
            self._put(queue, event)
        return view

    # ------------------------------------------------------------- events

    def subscribe(self, admin: bool) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=256)
        self._listeners[queue] = admin
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._listeners.pop(queue, None)

    @staticmethod
    def _put(queue: asyncio.Queue, event: dict[str, Any]) -> None:
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            pass  # slow consumer; it catches up from the next snapshot

    def _broadcast(self, event: dict[str, Any], *, entity_id: str | None = None) -> None:
        for queue, admin in list(self._listeners.items()):
            if entity_id is None or self.visible(entity_id, admin):
                self._put(queue, event)

    def _broadcast_entity(self, entity_id: str) -> None:
        if self._listeners:
            self._broadcast({"type": "entity", "entity": self.view(entity_id)}, entity_id=entity_id)
