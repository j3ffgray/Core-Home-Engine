"""CoreClient: the only way a flow touches a service, through the same public REST/WebSocket API any client uses.

In-process, requests go straight into CORE's ASGI app (``httpx.ASGITransport``): no sockets, no port, and the
same routes, validation and auth as from the LAN. Each in-process request is marked with the flow manager's
internal token in its ASGI scope (``scope["chs.internal"]``), which nothing outside the process can set, and
which ``chs_server.auth`` accepts at API-key level (never admin). In-process it sends no keys of its own: the
server's admin key never travels with a flow's requests. (``api_key=`` exists for tests and for a CORE whose
auth predates the internal token.)

Against another CORE (``base_url``), it is plain HTTP plus the services' ``/v1/<id>/ws`` sockets for events.

Watching a job: in-process, the service engine's ``hub`` (``chs_server.jobs.EventHub``) gives the same events its
socket sends; otherwise the socket (remote); otherwise ``GET /v1/<id>/jobs/<job>`` every half second, which is
also how the older mesh and rig services are watched. Every path yields events of the shape::

    {"event": "queued" | "started" | "stage" | "progress" | "done" | "failed" | "cancelled",
     "service": ..., "job": ..., "status": ..., "stage": ..., "progress": ..., "files"?, "urls"?, "uris"?, "error"?}
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import inspect
import json
import logging
import time
from typing import Any, AsyncIterator, Awaitable, Callable
from urllib.parse import quote, unquote_to_bytes, urlsplit

import httpx

log = logging.getLogger("chs_server.flows.client")

TERMINAL = ("done", "failed", "cancelled")
EVENTS = ("queued", "started", "stage", "progress", "done", "failed", "cancelled")


class CoreError(Exception):
    """A service answered with an error (or couldn't be reached)."""

    def __init__(self, message: str, *, code: str = "core_error", status: int | None = None,
                 service: str | None = None, job: dict[str, Any] | None = None,
                 details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status
        self.service = service
        self.job = job
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.status is not None:
            out["status"] = self.status
        if self.service:
            out["service"] = self.service
        for k, v in self.details.items():
            out.setdefault(k, v)
        return out


class JobFailed(CoreError):
    """A job ended failed or cancelled; ``job`` is its last JSON and ``code`` the job's error code."""


# ---------------------------------------------------------------------------- core:// URIs


def core_uri(service: str, job_id: str, file: str) -> str:
    return f"core://{service}/jobs/{job_id}/{file}"


def remote_core_url(uri: str) -> str | None:
    """``core://<host>:<port>/<service>/jobs/<job>/<file>`` (a job on another CORE) -> its http URL."""
    if not isinstance(uri, str) or not uri.startswith("core://"):
        return None
    parts = uri[len("core://"):].split("/")
    if len(parts) != 5 or parts[2] != "jobs" or not all(parts):
        return None
    host = parts[0] if ":" in parts[0] else f"{parts[0]}:8080"
    return f"http://{host}/v1/{parts[1]}/jobs/{parts[3]}/{parts[4]}"


def parse_core_uri(uri: str) -> tuple[str, str, str] | None:
    """``core://<service>/jobs/<job>/<file>`` -> (service, job, file); None for anything else."""
    if not isinstance(uri, str) or not uri.startswith("core://"):
        return None
    parts = uri[len("core://"):].split("/")
    if len(parts) != 4 or parts[1] != "jobs" or not all(parts):
        return None
    return parts[0], parts[2], parts[3]


def decode_data_url(uri: str) -> bytes:
    head, sep, payload = uri.partition(",")
    if not sep:
        raise CoreError("a data: URL needs a comma", code="invalid_request", status=400)
    if head.endswith(";base64"):
        try:
            return base64.b64decode(payload, validate=False)
        except (binascii.Error, ValueError):
            raise CoreError("the data: URL isn't valid base64", code="invalid_request", status=400) from None
    return unquote_to_bytes(payload)


def normalize_job(service: str, job: dict[str, Any]) -> dict[str, Any]:
    """Fill in ``service`` and ``uris`` for services (mesh, rig) whose job JSON predates core:// URIs."""
    if not isinstance(job, dict):
        return job
    out = dict(job)
    out.setdefault("service", service)
    files = out.get("files") or []
    if isinstance(files, dict):
        files = list(files)
    if not out.get("uris") and out.get("id"):
        out["uris"] = {f: core_uri(service, out["id"], f) for f in files}
    return out


def _error_from_response(r: httpx.Response, service: str | None, path: str) -> CoreError:
    code, message, details = "http_error", f"{r.request.method} {path} answered {r.status_code}", {}
    try:
        body = r.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        err = body.get("error") if isinstance(body.get("error"), dict) else body.get("detail")
        if isinstance(err, dict):
            code = str(err.get("code") or code)
            message = str(err.get("message") or message)
            details = {k: v for k, v in err.items() if k not in ("code", "message")}
        elif isinstance(err, str):
            message = err
        elif isinstance(err, list) and err:  # FastAPI's 422 list of problems
            code = "invalid_request"
            message = "; ".join(f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}" for e in err
                                if isinstance(e, dict))
    return CoreError(message, code=code, status=r.status_code, service=service, details=details)


class _InternalMark:
    """ASGI wrapper that marks every in-process request as coming from the flow manager."""

    def __init__(self, app, token: str | None) -> None:
        self.app = app
        self.token = token

    async def __call__(self, scope, receive, send):
        if self.token and scope.get("type") in ("http", "websocket"):
            scope = {**scope, "chs.internal": self.token}
        await self.app(scope, receive, send)


async def _maybe_await(value):
    if inspect.isawaitable(value):
        return await value
    return value


class CoreClient:
    def __init__(self, app=None, base_url: str | None = None, api_key: str | None = None,
                 admin_key: str | None = None, *, internal_token: str | None = None, poll_interval: float = 0.5,
                 timeout: float = 120.0, poll_grace_s: float = 120.0) -> None:
        if app is None and not base_url:
            raise ValueError("CoreClient needs an app (in-process) or a base_url (another CORE)")
        self.app = app if not base_url else None
        self.base_url = base_url.rstrip("/") if base_url else None
        self.poll_interval = poll_interval
        self.poll_grace_s = poll_grace_s
        self._no_ws: set[str] = set()
        if self.app is not None:
            admin_key = None  # in-process requests are never admin
        self.api_key, self.admin_key = api_key or None, admin_key or None
        headers = {"User-Agent": "core-flows"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        if self.admin_key:
            headers["X-Admin-Key"] = self.admin_key
        if self.app is not None:
            transport = httpx.ASGITransport(app=_InternalMark(app, internal_token), client=("127.0.0.1", 0))
            self.http = httpx.AsyncClient(transport=transport, base_url="http://core", headers=headers,
                                          timeout=httpx.Timeout(timeout))
        else:
            self.http = httpx.AsyncClient(base_url=self.base_url, headers=headers, trust_env=False,
                                          timeout=httpx.Timeout(timeout, connect=10.0))
        self._outside: httpx.AsyncClient | None = None

    @property
    def remote(self) -> bool:
        return self.app is None

    async def aclose(self) -> None:
        await self.http.aclose()
        if self._outside is not None:
            await self._outside.aclose()

    async def __aenter__(self) -> "CoreClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    # -- plumbing -----------------------------------------------------------

    async def _request(self, method: str, path: str, *, service: str | None = None, raw: bool = False,
                       **kwargs) -> Any:
        try:
            r = await self.http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise CoreError(f"couldn't reach {path}: {type(exc).__name__}: {exc}", code="unreachable",
                            service=service) from None
        if r.status_code >= 400:
            raise _error_from_response(r, service, path)
        if raw:
            return r.content
        try:
            return r.json()
        except ValueError:
            raise CoreError(f"{path} didn't answer JSON", code="bad_response", status=r.status_code,
                            service=service) from None

    # -- services -----------------------------------------------------------

    async def services(self) -> dict[str, Any]:
        """``GET /v1/services``: every service with its state and health."""
        return await self._request("GET", "/v1/services")

    async def service(self, service_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/v1/services/{quote(service_id)}", service=service_id)

    async def start_service(self, service_id: str, *, wait: bool = True) -> dict[str, Any]:
        """Switch a service on (admin). ``wait``: answer once it has started."""
        return await self._request("POST", f"/v1/services/{quote(service_id)}/start",
                                   params={"wait": "true" if wait else "false"}, service=service_id)

    async def schema(self, service: str) -> dict[str, Any]:
        return await self._request("GET", f"/v1/{service}/schema", service=service)

    # -- jobs ---------------------------------------------------------------

    async def submit(self, service: str, request: dict[str, Any]) -> dict[str, Any]:
        job = await self._request("POST", f"/v1/{service}/jobs", json=request, service=service)
        return normalize_job(service, job)

    async def submit_form(self, service: str, params: dict[str, Any],
                          files: dict[str, tuple[str, bytes, str]]) -> dict[str, Any]:
        job = await self._request("POST", f"/v1/{service}/jobs/form", data={"params": json.dumps(params)},
                                  files=files, service=service)
        return normalize_job(service, job)

    async def get(self, service: str, job_id: str) -> dict[str, Any]:
        return normalize_job(service, await self._request("GET", f"/v1/{service}/jobs/{quote(job_id)}",
                                                          service=service))

    async def cancel(self, service: str, job_id: str) -> dict[str, Any] | None:
        try:
            return normalize_job(service, await self._request("POST", f"/v1/{service}/jobs/{quote(job_id)}/cancel",
                                                              service=service))
        except CoreError as exc:
            log.info("couldn't cancel %s job %s: %s", service, job_id, exc.message)
            return None

    async def fetch(self, service: str, job_id: str, file: str) -> bytes:
        return await self._request("GET", f"/v1/{service}/jobs/{quote(job_id)}/{quote(file)}", service=service,
                                   raw=True)

    async def fetch_uri(self, uri: str) -> bytes:
        """The bytes behind a ``core://``, ``data:`` or ``http(s)://`` reference."""
        parsed = parse_core_uri(uri)
        if parsed:
            return await self.fetch(*parsed)
        if uri.startswith("data:"):
            return decode_data_url(uri)
        remote = remote_core_url(uri)
        if remote:
            uri = remote
        scheme = urlsplit(uri).scheme.lower()
        if scheme in ("http", "https"):
            if self._outside is None:
                self._outside = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0), follow_redirects=True)
            try:
                r = await self._outside.get(uri, headers={"X-API-Key": self.api_key} if remote and self.api_key else None)
            except httpx.HTTPError as exc:
                raise CoreError(f"couldn't download {uri}: {exc}", code="unreachable") from None
            if r.status_code >= 400:
                raise CoreError(f"{uri} answered {r.status_code}", code="download_failed", status=r.status_code)
            return r.content
        raise CoreError(f"not a core://, data: or http(s) URL: {uri[:80]}", code="invalid_request", status=400)

    # -- watching -----------------------------------------------------------

    async def watch(self, service: str, job_id: str) -> AsyncIterator[dict[str, Any]]:
        """Events for one job until it finishes (the last event is done, failed or cancelled)."""
        hub = self._hub(service)
        if hub is not None:
            async with contextlib.aclosing(self._watch_hub(hub, service, job_id)) as events:
                async for event in events:
                    yield event
            return
        if self.remote and service not in self._no_ws:
            try:
                async with contextlib.aclosing(self._watch_ws(service, job_id)) as events:
                    async for event in events:
                        yield event
                return
            except CoreError as exc:  # the socket answered (e.g. job_not_found): polling will say what's wrong
                log.debug("watching %s job %s over its socket: %s; polling", service, job_id, exc.message)
            except _connection_errors() as exc:  # no socket here (mesh, rig), or it dropped
                self._no_ws.add(service)
                log.debug("no socket for %s (%s: %s); polling its jobs", service, type(exc).__name__, exc)
        async with contextlib.aclosing(self._watch_poll(service, job_id)) as events:
            async for event in events:
                yield event

    async def wait(self, service: str, job_id: str, timeout: float | None = None,
                   on_event: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None) -> dict[str, Any]:
        """Wait for a job to finish and return its JSON; raise JobFailed if it failed or was cancelled."""

        async def run() -> dict[str, Any]:
            last: dict[str, Any] | None = None
            async with contextlib.aclosing(self.watch(service, job_id)) as events:
                async for event in events:
                    last = event
                    if on_event is not None:
                        await _maybe_await(on_event(event))
                    if event.get("event") in TERMINAL:
                        break
            try:
                return await self.get(service, job_id)
            except CoreError:
                if last is None:
                    raise
                return normalize_job(service, {"id": job_id, **{k: v for k, v in last.items() if k != "event"},
                                               "status": last.get("status") or last.get("event")})

        job = await asyncio.wait_for(run(), timeout) if timeout else await run()
        if job.get("status") != "done":
            err = job.get("error") or {}
            if not isinstance(err, dict):
                err = {"message": str(err)}
            status = job.get("status")
            raise JobFailed(err.get("message") or f"{service} job {job_id} {status}",
                            code=err.get("code") or ("cancelled" if status == "cancelled" else "job_failed"),
                            service=service, job=job,
                            details={k: v for k, v in err.items() if k not in ("code", "message")})
        return job

    def _hub(self, service: str):
        if self.app is None:
            return None
        engine = getattr(self.app.state, service, None)
        hub = getattr(engine, "hub", None)
        return hub if hub is not None and hasattr(hub, "subscribe") else None

    @staticmethod
    def _event(service: str, job: dict[str, Any], name: str) -> dict[str, Any]:
        event = {"event": name, "service": service, "job": job.get("id"), "status": job.get("status"),
                 "stage": job.get("stage"), "progress": job.get("progress")}
        if name in TERMINAL:
            for k in ("files", "urls", "uris", "error"):
                if job.get(k) is not None:
                    event[k] = job[k]
        return event

    async def _poll_once(self, service: str, job_id: str, since: float | None) -> tuple[dict | None, float | None]:
        """One GET; transient trouble (the service restarting, 503, unreachable) is tolerated for a while."""
        try:
            return await self.get(service, job_id), None
        except CoreError as exc:
            transient = exc.status in (502, 503, 504) or exc.code == "unreachable"
            if not transient:
                raise
            since = since or time.monotonic()
            if time.monotonic() - since > self.poll_grace_s:
                raise
            return None, since

    async def _watch_poll(self, service: str, job_id: str) -> AsyncIterator[dict[str, Any]]:
        status = stage = progress = None
        trouble: float | None = None
        while True:
            job, trouble = await self._poll_once(service, job_id, trouble)
            if job is not None:
                s = job.get("status")
                if s != status:
                    if s == "queued":
                        yield self._event(service, job, "queued")
                    elif s == "running":
                        yield self._event(service, job, "started")
                    elif s in TERMINAL:
                        yield self._event(service, job, s)
                        return
                    status = s
                    stage, progress = job.get("stage"), job.get("progress")
                else:
                    if job.get("stage") != stage:
                        stage = job.get("stage")
                        progress = job.get("progress")
                        yield self._event(service, job, "stage")
                    elif job.get("progress") != progress:
                        progress = job.get("progress")
                        yield self._event(service, job, "progress")
            await asyncio.sleep(self.poll_interval)

    async def _watch_hub(self, hub, service: str, job_id: str) -> AsyncIterator[dict[str, Any]]:
        """The engine's EventHub, checked against GET every couple of seconds (a restarted engine has a new hub)."""
        async with _subscription(hub, job_id) as next_event:
            job = await self.get(service, job_id)
            if job.get("status") in TERMINAL:
                yield self._event(service, job, job["status"])
                return
            yield self._event(service, job, "queued" if job.get("status") == "queued" else "started")
            while True:
                try:
                    event = await asyncio.wait_for(next_event(), 2.0)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    try:
                        job = await self.get(service, job_id)
                    except CoreError:
                        break  # the service went away under us: poll from here
                    if job.get("status") in TERMINAL:
                        yield self._event(service, job, job["status"])
                        return
                    if self._hub(service) is not hub:
                        break
                    continue
                if not isinstance(event, dict) or event.get("job") not in (None, job_id) \
                        or event.get("event") not in EVENTS:
                    continue
                event = {**event, "service": event.get("service") or service, "job": job_id}
                yield event
                if event.get("event") in TERMINAL:
                    return
        async with contextlib.aclosing(self._watch_poll(service, job_id)) as events:
            async for event in events:
                yield event

    def _ws_url(self, service: str) -> str:
        assert self.base_url is not None
        url = self.base_url.replace("https://", "wss://", 1).replace("http://", "ws://", 1) + f"/v1/{service}/ws"
        if self.api_key:
            url += f"?api_key={quote(self.api_key)}"
        return url

    async def _watch_ws(self, service: str, job_id: str) -> AsyncIterator[dict[str, Any]]:
        import websockets  # only needed for a remote CORE

        async with websockets.connect(self._ws_url(service), open_timeout=10, max_size=None) as ws:
            await ws.send(json.dumps({"op": "watch", "job": job_id}))
            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), 30.0)
                except asyncio.TimeoutError:
                    job = await self.get(service, job_id)
                    if job.get("status") in TERMINAL:
                        yield self._event(service, job, job["status"])
                        return
                    continue
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("event") == "error":
                    err = event.get("error") if isinstance(event.get("error"), dict) else {"message": str(event.get("error"))}
                    raise CoreError(err.get("message") or "the socket answered an error", code=err.get("code") or "ws_error",
                                    service=service)
                if event.get("job") != job_id or event.get("event") not in EVENTS:
                    continue  # "watching" and friends
                yield {**event, "service": event.get("service") or service}
                if event.get("event") in TERMINAL:
                    return


def _connection_errors() -> tuple[type[BaseException], ...]:
    """Errors that mean "there's no usable socket", as opposed to an answer on one."""
    errors: list[type[BaseException]] = [OSError, asyncio.TimeoutError, EOFError]
    try:
        import websockets.exceptions as wse

        errors += [wse.InvalidHandshake, wse.ConnectionClosed]
        if hasattr(wse, "InvalidURI"):
            errors.append(wse.InvalidURI)
    except ImportError:
        pass
    return tuple(errors)


@contextlib.asynccontextmanager
async def _subscription(hub, job_id: str):
    """Adapt ``hub.subscribe(job_id)`` to a ``next_event()`` coroutine, whatever shape the hub hands back."""
    sub = hub.subscribe(job_id)
    if inspect.isawaitable(sub):
        sub = await sub
    entered = None
    if hasattr(sub, "__aenter__"):
        entered = sub
        sub = await sub.__aenter__()
    try:
        if isinstance(sub, asyncio.Queue) or hasattr(sub, "get"):
            queue = sub

            async def next_event():
                return await queue.get()
        elif hasattr(sub, "__anext__") or hasattr(sub, "__aiter__"):
            iterator = sub.__aiter__() if hasattr(sub, "__aiter__") else sub

            async def next_event():
                return await iterator.__anext__()
        else:
            raise TypeError(f"don't know how to read events from {type(sub).__name__}")
        yield next_event
    finally:
        if entered is not None:
            with contextlib.suppress(Exception):
                await entered.__aexit__(None, None, None)
        elif callable(getattr(sub, "close", None)):  # chs_server.jobs.Subscription
            with contextlib.suppress(Exception):
                await _maybe_await(sub.close())
        elif callable(getattr(hub, "unsubscribe", None)):
            with contextlib.suppress(Exception):
                try:
                    await _maybe_await(hub.unsubscribe(sub))
                except TypeError:
                    await _maybe_await(hub.unsubscribe(job_id, sub))
