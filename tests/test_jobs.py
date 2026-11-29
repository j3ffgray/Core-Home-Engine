"""The shared job API (chs_server.jobs) with two toy services: REST, forms, core:// hand-offs, the
WebSocket (events and a live session), cancelling, timeouts and history across restarts."""

from __future__ import annotations

import asyncio
import base64
import json
import socket
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from chs_server.errors import ChsError, InputError
from chs_server.jobs import Job, JobEngine, LiveSession, job_router, resolve_input

LOCAL = ("127.0.0.1", 50000)


class EchoRequest(BaseModel):
    text: str = Field("", max_length=100)
    delay: float = 0.0
    fail: bool = False
    stubborn: bool = False  # ignore cancel requests (tests the hard cancel)
    extra: str | None = None  # an optional file input, as a URI


class EchoEngine(JobEngine):
    service_id = "echo"
    files = {"out.txt": "text/plain", "info.json": "application/json"}
    main_file = "out.txt"
    file_inputs = {"extra": "text appended to the output"}
    optional_inputs = frozenset({"extra"})
    outputs = {"out.txt": "text"}
    request_model = EchoRequest
    stages = ("think", "write")
    cancel_grace_s = 0.2

    async def run(self, ctx):
        p = ctx.params
        if p["fail"]:
            raise InputError("asked to fail")
        ctx.stage("think", 0.1)
        steps = 10
        for i in range(steps):
            await asyncio.sleep(p["delay"] / steps)
            if not p["stubborn"]:
                ctx.check_cancelled()
            ctx.progress(0.1 + 0.8 * (i + 1) / steps)
        ctx.stage("write")
        text = p["text"]
        if ctx.has_input("extra"):
            text += ctx.input("extra").read_text()
        ctx.add_file("out.txt").write_text(text)
        ctx.add_file("never-written.txt")
        ctx.job.stats["chars"] = len(text)


class UpperEngine(JobEngine):
    service_id = "upper"
    files = {"upper.txt": "text/plain"}
    main_file = "upper.txt"
    file_inputs = {"source": "a text file"}

    async def run(self, ctx):
        ctx.add_file("upper.txt").write_text(ctx.input("source").read_text().upper())


class EchoSession(LiveSession):
    def __init__(self, engine):
        self.engine = engine
        self.closed = False

    async def open(self, msg):
        self.rate = msg.get("rate", 50)
        return {"rate": self.rate}

    async def message(self, msg):
        if msg.get("op") == "say":
            return {"event": "said", "text": msg.get("text", "").upper()}
        raise InputError("unknown op")

    async def binary(self, data):
        return data[::-1]

    async def run(self, send):
        for i in range(3):
            await send(bytes([i]))
            await asyncio.sleep(1 / self.rate)
        await send({"event": "tick_done"})


def make_app(root: Path, api_key: str = "", **engine_kwargs) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = SimpleNamespace(api_key=api_key, admin_key="")
        app.state.echo = EchoEngine(app.state.settings, app, root=root / "echo", **engine_kwargs)
        app.state.upper = UpperEngine(app.state.settings, app, root=root / "upper")
        app.state.stopped = None
        await app.state.echo.start()
        await app.state.upper.start()
        try:
            yield
        finally:
            await app.state.echo.stop()
            await app.state.upper.stop()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(ChsError)
    async def handler(_: Request, exc: ChsError):
        return JSONResponse(status_code=exc.status_code, content={"error": exc.to_dict()})

    app.include_router(job_router("echo", lambda r: r.app.state.echo, live=EchoSession))
    app.include_router(job_router("upper", lambda r: r.app.state.upper))
    app.include_router(job_router("stopped", lambda r: None))
    return app


@pytest.fixture
def root():
    return Path(tempfile.mkdtemp(prefix="core-jobs-test-"))


@pytest.fixture
def tc(root):
    with TestClient(make_app(root), client=LOCAL) as client:
        yield client


def wait_job(tc, service, job_id, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = tc.get(f"/v1/{service}/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} didn't finish: {job}")


# ---------------------------------------------------------------------------- REST


def test_rest_lifecycle(tc, root):
    schema = tc.get("/v1/echo/schema").json()
    assert schema["live"] is True and schema["stages"] == ["think", "write"] and schema["main_file"] == "out.txt"
    assert "text" in schema["request"]["properties"] and schema["file_inputs"] == {"extra": "text appended to the output"}
    assert tc.get("/v1/upper/schema").json()["live"] is False

    r = tc.post("/v1/echo/jobs", json={"text": "hello", "delay": 0.05})
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["status"] in ("queued", "running") and job["service"] == "echo"
    done = wait_job(tc, "echo", job["id"])
    assert done["status"] == "done" and done["progress"] == 1.0 and done["stage"] == "done"
    assert done["files"] == ["out.txt"]  # never-written.txt was dropped
    assert done["urls"] == {"out.txt": f"/v1/echo/jobs/{job['id']}/out.txt"}
    assert done["uris"] == {"out.txt": f"core://echo/jobs/{job['id']}/out.txt"}
    assert done["stats"] == {"chars": 5} and done["timings"]["job_ms"] > 0 and done["elapsed_s"] is not None
    f = tc.get(done["urls"]["out.txt"])
    assert f.status_code == 200 and f.text == "hello" and f.headers["content-type"].startswith("text/plain")
    assert (root / "echo" / job["id"] / "job.json").exists()

    assert tc.get(f"/v1/echo/jobs/{job['id']}/never-written.txt").status_code == 404
    assert tc.get(f"/v1/echo/jobs/{job['id']}/job.json").status_code == 404  # only registered outputs
    assert tc.get("/v1/echo/jobs/nope").json()["error"]["code"] == "job_not_found"
    assert tc.get("/v1/echo/jobs/..%2F..%2Fetc").status_code == 404

    listing = tc.get("/v1/echo/jobs").json()
    assert listing["jobs"][0]["id"] == job["id"] and listing["queued"] == 0
    status = tc.get("/v1/echo/status").json()
    assert status["state"] == "ready" and status["jobs"] == {"done": 1} and status["timings"]["count"] == 1

    gen = tc.post("/v1/echo/generate", json={"text": "made"})
    assert gen.status_code == 200 and gen.text == "made"
    assert gen.headers["x-core-uri"] == f"core://echo/jobs/{gen.headers['x-core-job']}/out.txt"
    failed = tc.post("/v1/echo/generate", json={"fail": True})
    assert failed.status_code == 502 and failed.json()["error"]["code"] == "invalid_request"
    assert failed.json()["job"]["status"] == "failed"
    slow = tc.post("/v1/echo/generate?timeout=1", json={"delay": 3})
    assert slow.status_code == 504 and slow.json()["error"]["code"] == "timeout"
    tc.post(f"/v1/echo/jobs/{slow.json()['job']['id']}/cancel")

    bad = tc.post("/v1/echo/jobs", json={"text": "x" * 200})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_request" and "text" in bad.json()["error"]["message"]
    assert tc.post("/v1/echo/jobs", content=b"[1, 2]").status_code == 400
    missing = tc.post("/v1/upper/jobs", json={})
    assert missing.status_code == 400 and "source is missing" in missing.json()["error"]["message"]

    assert tc.delete(f"/v1/echo/jobs/{job['id']}").json() == {"deleted": job["id"]}
    assert not (root / "echo" / job["id"]).exists()
    assert tc.get(f"/v1/echo/jobs/{job['id']}").status_code == 404

    stopped = tc.get("/v1/stopped/status")
    assert stopped.status_code == 503 and stopped.json()["error"]["code"] == "service_stopped"


def test_form_upload(tc):
    r = tc.post("/v1/upper/jobs/form", files={"source": ("notes.txt", b"shout this", "text/plain")})
    assert r.status_code == 202, r.text
    job = wait_job(tc, "upper", r.json()["id"])
    assert job["status"] == "done" and job["inputs"] == {"source": "in/source.txt"}
    assert tc.get(job["urls"]["upper.txt"]).text == "SHOUT THIS"

    r = tc.post("/v1/echo/jobs/form", data={"params": json.dumps({"text": "a-"}), "delay": "0"},
                files={"extra": ("x.txt", b"b", "text/plain")})
    job = wait_job(tc, "echo", r.json()["id"])
    assert tc.get(job["urls"]["out.txt"]).text == "a-b" and job["params"]["delay"] == 0.0
    assert tc.post("/v1/echo/jobs/form", data={"params": "{oops"}).status_code == 400
    unknown = tc.post("/v1/echo/jobs/form", files={"other": ("x.txt", b"b", "text/plain")})
    assert unknown.status_code == 400 and "unknown file input" in unknown.json()["error"]["message"]


def test_inputs_between_services(tc, root):
    first = wait_job(tc, "echo", tc.post("/v1/echo/jobs", json={"text": "passed along"}).json()["id"])
    r = tc.post("/v1/upper/jobs", json={"source": first["uris"]["out.txt"]})
    assert r.status_code == 202, r.text
    second = wait_job(tc, "upper", r.json()["id"])
    assert second["status"] == "done" and tc.get(second["urls"]["upper.txt"]).text == "PASSED ALONG"
    assert second["params"]["source"] == first["uris"]["out.txt"] and second["inputs"]["source"] == "in/source.txt"

    data = "data:text/plain;base64," + base64.b64encode(b"from data").decode()
    third = wait_job(tc, "upper", tc.post("/v1/upper/jobs", json={"source": data}).json()["id"])
    assert tc.get(third["urls"]["upper.txt"]).text == "FROM DATA"

    running = tc.post("/v1/echo/jobs", json={"delay": 2}).json()
    errors = {
        f"core://echo/jobs/{running['id']}/out.txt": 409,
        "core://echo/jobs/000000000000/out.txt": 404,
        f"core://echo/jobs/{first['id']}/nothing.txt": 404,
        "core://nosuch/jobs/abc/out.txt": 400,
        "core://stopped/jobs/abc/out.txt": 503,
        "core://echo/elsewhere": 400,
        "ftp://example/file": 400,
        "data:text/plain;base64,@@@": 400,
    }
    for uri, code in errors.items():
        r = tc.post("/v1/upper/jobs", json={"source": uri})
        assert r.status_code == code, (uri, r.text)
    tc.post(f"/v1/echo/jobs/{running['id']}/cancel")
    # failed submits leave no job folders behind
    assert len([p for p in (root / "upper").iterdir()]) == 2


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def input_settings(monkeypatch):
    """Set CHS_CORE_PEERS / CHS_ALLOW_PRIVATE_URLS for one test."""
    from chs_server import jobs

    def apply(**env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        jobs.job_settings.cache_clear()

    yield apply
    for k in ("CHS_CORE_PEERS", "CHS_ALLOW_PRIVATE_URLS"):
        monkeypatch.delenv(k, raising=False)
    jobs.job_settings.cache_clear()


@pytest.fixture
def http_server():
    """A real HTTP server on 127.0.0.1 standing in for another CORE and for web hosts."""
    import uvicorn
    from fastapi.responses import PlainTextResponse, RedirectResponse

    remote = FastAPI()

    @remote.get("/v1/echo/jobs/{job_id}/in/{name}")
    async def serve_input(job_id: str, name: str):
        return PlainTextResponse(f"input {job_id}/{name}")

    @remote.get("/v1/echo/jobs/{job_id}/{name}")
    async def serve(job_id: str, name: str, request: Request):
        if job_id == "missing":
            return JSONResponse(status_code=404, content={"error": {"code": "job_not_found", "message": "no such job"}})
        return PlainTextResponse(f"{job_id}/{name} key={request.headers.get('x-api-key')}" + "x" * (5000 if name == "big.txt" else 0))

    @remote.get("/redirect")
    async def redirect(to: str):
        return RedirectResponse(to, status_code=302)

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(remote, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    yield port
    server.should_exit = True
    thread.join(5)


KEYED_APP = SimpleNamespace(state=SimpleNamespace(settings=SimpleNamespace(api_key="secret")))


def test_remote_core_inputs_need_a_peer(tmp_path, http_server, input_settings):
    port = http_server
    uri = f"core://127.0.0.1:{port}/echo/jobs/abc/out.txt"

    async def go():
        with pytest.raises(ChsError) as e:  # not a peer: refused, and the key never leaves
            await resolve_input(KEYED_APP, uri, tmp_path / "a", max_bytes=1000)
        assert "CHS_CORE_PEERS" in e.value.message
        input_settings(CHS_CORE_PEERS=f"10.9.9.9, 127.0.0.1:{port}")
        p = await resolve_input(KEYED_APP, uri, tmp_path / "a", max_bytes=1000)
        assert p.name == "a.txt" and p.read_text() == "abc/out.txt key=secret"  # peers get the key
        p = await resolve_input(KEYED_APP, f"core://127.0.0.1:{port}/echo/jobs/abc/in/glb.glb", tmp_path / "g",
                                max_bytes=1000)
        assert p.name == "g.glb" and p.read_text() == "input abc/glb.glb"
        with pytest.raises(ChsError) as e:
            await resolve_input(KEYED_APP, f"core://127.0.0.1:{port}/echo/jobs/missing/out.txt", tmp_path / "c",
                                max_bytes=1000)
        assert e.value.code == "job_not_found" and "no such job" in e.value.message

    asyncio.run(go())


def test_http_inputs(tmp_path, http_server, input_settings, monkeypatch):
    port = http_server
    base = f"http://127.0.0.1:{port}"

    async def go():
        with pytest.raises(ChsError) as e:  # this machine: refused by default
            await resolve_input(KEYED_APP, f"{base}/v1/echo/jobs/j/x.txt", tmp_path / "b.bin", max_bytes=1000)
        assert "CHS_ALLOW_PRIVATE_URLS" in e.value.message
        for host in ("http://10.0.0.1/x", "http://169.254.169.254/latest", "http://0.0.0.0/x", "http://[::1]/x",
                     "http://[::ffff:127.0.0.1]/x", "http://localhost/x"):
            with pytest.raises(ChsError):
                await resolve_input(KEYED_APP, host, tmp_path / "z", max_bytes=1000)

        input_settings(CHS_ALLOW_PRIVATE_URLS="true")
        p = await resolve_input(KEYED_APP, f"{base}/v1/echo/jobs/j/x.txt", tmp_path / "b.bin", max_bytes=1000)
        assert p.name == "b.bin" and p.read_text() == "j/x.txt key=None"  # plain URLs never get the key
        p = await resolve_input(KEYED_APP, f"{base}/redirect?to=/v1/echo/jobs/r/y.txt", tmp_path / "r", max_bytes=1000)
        assert p.read_text() == "r/y.txt key=None"  # redirects are followed, hop by hop
        with pytest.raises(ChsError) as e:
            await resolve_input(KEYED_APP, f"{base}/v1/echo/jobs/j/big.txt", tmp_path / "d", max_bytes=1000)
        assert e.value.code == "request_too_large"
        with pytest.raises(ChsError) as e:
            await resolve_input(KEYED_APP, f"http://127.0.0.1:{_free_port()}/nothing", tmp_path / "e", max_bytes=1000)
        assert e.value.code == "invalid_request"

        # every hop is checked: 127.0.0.1 counts as public here, but a redirect to localhost is refused
        from chs_server import jobs

        input_settings(CHS_ALLOW_PRIVATE_URLS="false")
        real_check = jobs._check_host

        async def check(host, p):
            if host != "127.0.0.1":
                await real_check(host, p)

        monkeypatch.setattr(jobs, "_check_host", check)
        p = await resolve_input(KEYED_APP, f"{base}/v1/echo/jobs/j/x.txt", tmp_path / "ok", max_bytes=1000)
        assert p.read_text().startswith("j/x.txt")
        with pytest.raises(ChsError) as e:
            await resolve_input(KEYED_APP, f"{base}/redirect?to=http://localhost:{port}/v1/echo/jobs/j/x.txt",
                                tmp_path / "rr", max_bytes=1000)
        assert "localhost" in e.value.message and not (tmp_path / "rr").exists()

    asyncio.run(go())


def test_input_copies_are_served_and_kept_out_of_params(tc):
    data = "data:text/plain;base64," + base64.b64encode(b"from data" * 3).decode()
    spaced = data[:30] + "\n  " + data[30:]  # line breaks in base64 are fine
    first = wait_job(tc, "upper", tc.post("/v1/upper/jobs", json={"source": spaced}).json()["id"])
    assert first["status"] == "done", first
    own = f"core://upper/jobs/{first['id']}/in/source.txt"
    assert first["params"]["source"] == own and first["input_uris"] == {"source": own}  # no data: URL kept
    assert "base64" not in json.dumps(first)
    assert tc.get(first["input_urls"]["source"]).text == "from data" * 3

    # a later job points at the earlier job's input copy instead of sending it again
    second = wait_job(tc, "upper", tc.post("/v1/upper/jobs", json={"source": own}).json()["id"])
    assert tc.get(second["urls"]["upper.txt"]).text == "FROM DATA" * 3
    assert second["params"]["source"] == own  # a URI param is kept as sent

    up = tc.post("/v1/upper/jobs/form", files={"source": ("n.txt", b"uploaded", "text/plain")}).json()
    assert up["params"]["source"] == f"core://upper/jobs/{up['id']}/in/source.txt"

    jid = first["id"]
    for bad in ("..%2Fjob.json", "job.json", "source.txt.part", "nothing.txt"):
        assert tc.get(f"/v1/upper/jobs/{jid}/in/{bad}").status_code in (400, 404), bad
    r = tc.post("/v1/upper/jobs", json={"source": f"core://upper/jobs/{jid}/in/..%2Fjob.json"})
    assert r.status_code in (400, 404)


# ---------------------------------------------------------------------------- WebSocket


def receive_until(ws, event: str, limit: int = 100) -> list[dict]:
    got = []
    for _ in range(limit):
        msg = ws.receive_json()
        got.append(msg)
        if msg.get("event") == event:
            return got
    raise AssertionError(f"no {event} event in {got}")


def test_websocket_submit_and_watch(tc):
    with tc.websocket_connect("/v1/echo/ws") as ws:
        ws.send_json({"op": "submit", "request": {"text": "ws", "delay": 0.1}, "id": 7})
        events = receive_until(ws, "done")
        kinds = [e["event"] for e in events]
        assert kinds[0] == "queued" and events[0]["info"]["status"] in ("queued", "running")
        assert "started" in kinds and "stage" in kinds and "progress" in kinds and kinds.count("queued") == 1
        assert all(e["ref"] == 7 and e["job"] == events[0]["job"] for e in events)
        assert events[-1]["uris"]["out.txt"].startswith("core://echo/jobs/")
        stages = [e["stage"] for e in events if e["event"] == "stage"]
        assert stages == ["think", "write"]

        # watching a finished job answers at once with how it ended
        ws.send_json({"op": "watch", "job": events[0]["job"], "id": "w"})
        assert ws.receive_json()["event"] == "watching"
        final = ws.receive_json()
        assert final["event"] == "done" and final["ref"] == "w"

        # watch a job submitted over REST
        job = tc.post("/v1/echo/jobs", json={"delay": 0.2}).json()
        ws.send_json({"op": "watch", "job": job["id"], "id": "x"})
        events = receive_until(ws, "done")
        assert events[0]["event"] == "watching" and all(e["ref"] == "x" for e in events)

        ws.send_json({"op": "submit", "request": {"fail": True}})
        events = receive_until(ws, "failed")
        assert events[-1]["error"]["code"] == "invalid_request" and "ref" not in events[-1]

        ws.send_json({"op": "submit", "request": {"text": "y" * 500}, "id": 1})
        err = ws.receive_json()
        assert err["event"] == "error" and err["ref"] == 1 and err["error"]["code"] == "invalid_request"
        ws.send_json({"op": "watch", "job": "nope", "id": 2})
        assert ws.receive_json()["error"]["code"] == "job_not_found"
        ws.send_text("not json")
        assert ws.receive_json()["error"]["code"] == "invalid_json"
        ws.send_json({"op": "dance", "id": 3})
        assert ws.receive_json()["error"]["code"] == "invalid_request"
        ws.send_bytes(b"abc")
        assert ws.receive_json()["error"]["code"] == "no_session"

        # watching everything sees other clients' jobs
        ws.send_json({"op": "watch", "id": "all"})
        assert ws.receive_json()["event"] == "watching"
        other = tc.post("/v1/echo/jobs", json={}).json()
        events = receive_until(ws, "done")
        assert events[0]["event"] == "queued" and events[0]["job"] == other["id"] and events[0]["ref"] == "all"

    with tc.websocket_connect("/v1/stopped/ws") as ws:
        ws.send_json({"op": "submit", "request": {}, "id": 1})
        assert ws.receive_json()["error"]["code"] == "service_stopped"


def test_websocket_live_session(tc):
    with tc.websocket_connect("/v1/echo/ws") as ws:
        ws.send_json({"op": "open", "rate": 100, "id": "o"})
        opened = ws.receive_json()
        assert opened == {"event": "opened", "service": "echo", "rate": 100, "ref": "o"}
        pushed = [ws.receive_bytes() for _ in range(3)]
        assert pushed == [b"\x00", b"\x01", b"\x02"]
        assert ws.receive_json() == {"event": "tick_done"}
        ws.send_bytes(b"abc")
        assert ws.receive_bytes() == b"cba"
        ws.send_json({"op": "say", "text": "hi", "id": 5})
        assert ws.receive_json() == {"event": "said", "text": "HI", "ref": 5}
        ws.send_json({"op": "close", "id": "c"})
        assert ws.receive_json() == {"event": "closed", "service": "echo", "was_open": True, "ref": "c"}
        ws.send_json({"op": "say", "text": "hi"})
        assert ws.receive_json()["event"] == "error"
    with tc.websocket_connect("/v1/upper/ws") as ws:
        ws.send_json({"op": "open", "id": 1})
        assert ws.receive_json()["error"]["code"] == "invalid_request"


def test_api_key(root):
    with TestClient(make_app(root, api_key="k"), client=("10.0.0.5", 5000)) as client:
        assert client.get("/v1/echo/status").status_code == 401
        assert client.get("/v1/echo/status", headers={"X-API-Key": "k"}).status_code == 200
        from starlette.websockets import WebSocketDisconnect

        with pytest.raises(WebSocketDisconnect) as e:
            with client.websocket_connect("/v1/echo/ws") as ws:
                ws.receive_json()
        assert e.value.code == 4401
        with client.websocket_connect("/v1/echo/ws?api_key=k") as ws:
            ws.send_json({"op": "ping", "id": 1})
            assert ws.receive_json()["event"] == "pong"


# ---------------------------------------------------------------------------- cancelling, limits, history


def test_cancel(tc):
    running = tc.post("/v1/echo/jobs", json={"delay": 5}).json()
    queued = tc.post("/v1/echo/jobs", json={"delay": 5}).json()
    deadline = time.time() + 5
    while tc.get(f"/v1/echo/jobs/{running['id']}").json()["status"] != "running" and time.time() < deadline:
        time.sleep(0.02)
    assert tc.get(f"/v1/echo/jobs/{queued['id']}").json()["queue_position"] == 1
    assert tc.delete(f"/v1/echo/jobs/{running['id']}").status_code == 409
    c = tc.post(f"/v1/echo/jobs/{queued['id']}/cancel").json()
    assert c["status"] == "cancelled"
    tc.post(f"/v1/echo/jobs/{running['id']}/cancel")
    job = wait_job(tc, "echo", running["id"], timeout=3)
    assert job["status"] == "cancelled" and job["error"]["code"] == "cancelled" and job["cancel_requested"]

    # a job that never checks is cancelled anyway after cancel_grace_s
    stubborn = tc.post("/v1/echo/jobs", json={"delay": 5, "stubborn": True}).json()
    time.sleep(0.2)
    t0 = time.time()
    tc.post(f"/v1/echo/jobs/{stubborn['id']}/cancel")
    job = wait_job(tc, "echo", stubborn["id"], timeout=3)
    assert job["status"] == "cancelled" and time.time() - t0 < 2
    # the engine still works afterwards
    assert wait_job(tc, "echo", tc.post("/v1/echo/jobs", json={"text": "ok"}).json()["id"])["status"] == "done"


def test_queue_limit_and_timeout(root):
    with TestClient(make_app(root, max_queue=1, job_timeout_s=0.3), client=LOCAL) as client:
        first = client.post("/v1/echo/jobs", json={"delay": 2}).json()
        time.sleep(0.1)
        assert client.post("/v1/echo/jobs", json={}).status_code == 202
        full = client.post("/v1/echo/jobs", json={})
        assert full.status_code == 429 and full.json()["error"]["code"] == "queue_full"
        job = wait_job(client, "echo", first["id"])
        assert job["status"] == "failed" and job["error"]["code"] == "timeout"


def test_history_survives_restart(root):
    app = make_app(root, keep_jobs=3)
    with TestClient(app, client=LOCAL) as client:
        ids = [wait_job(client, "echo", client.post("/v1/echo/jobs", json={"text": str(i)}).json()["id"])["id"]
               for i in range(4)]
        assert len(client.get("/v1/echo/jobs").json()["jobs"]) == 3  # the oldest was pruned
        assert not (root / "echo" / ids[0]).exists()
        long = client.post("/v1/echo/jobs", json={"delay": 10}).json()
    # switched off mid-job: the job failed with service_stopped
    data = json.loads((root / "echo" / long["id"] / "job.json").read_text())
    assert data["status"] == "failed" and data["error"]["code"] == "service_stopped"
    # a job that was running when the process died
    crashed = Job(id="deadbeef0001", created=time.time(), params={"text": ""}, status="running")
    (root / "echo" / crashed.id).mkdir()
    (root / "echo" / crashed.id / "job.json").write_text(json.dumps(crashed.to_json()))

    with TestClient(make_app(root, keep_jobs=10), client=LOCAL) as client:
        jobs = {j["id"]: j for j in client.get("/v1/echo/jobs").json()["jobs"]}
        assert set(ids[2:]) <= set(jobs) and ids[1] not in jobs and jobs[ids[3]]["status"] == "done"  # 5 jobs, keep 3
        assert client.get(f"/v1/echo/jobs/{ids[3]}/out.txt").text == "3"
        assert jobs["deadbeef0001"]["status"] == "failed" and jobs["deadbeef0001"]["error"]["code"] == "server_restarted"
        # finished jobs from before the restart still feed other services
        r = client.post("/v1/upper/jobs", json={"source": f"core://echo/jobs/{ids[2]}/out.txt"})
        assert client.get(wait_job(client, "upper", r.json()["id"])["urls"]["upper.txt"]).text == "2"


def test_hub_subscription(root):
    async def go():
        engine = EchoEngine(SimpleNamespace(), None, root=root / "hub")
        await engine.start()
        try:
            everything = engine.hub.subscribe()
            job = await engine.submit({"text": "x"})
            with engine.hub.subscribe(job.id) as sub:
                kinds = [e["event"] async for e in sub]  # ends after the job's last event
            assert kinds[0] == "started" and kinds[-1] == "done"
            assert (await everything.get())["event"] == "queued"
            await engine.wait(job, 5)
            assert job.status == "done"
            everything.close()
            assert not engine.hub.subscribers
        finally:
            await engine.stop()

    asyncio.run(go())


def test_submit_races(root):
    """Inputs take time to fetch: the queue limit and a stopping engine are checked again before queueing."""

    class SlowAccept(EchoEngine):
        async def accept(self, job):
            await asyncio.sleep(0.2)

    async def go():
        engine = SlowAccept(SimpleNamespace(), None, root=root / "race", max_queue=2)
        await engine.start()
        engine.state = "loading"  # hold the queue so nothing starts running
        results = await asyncio.gather(*(engine.submit({"text": str(i)}) for i in range(5)), return_exceptions=True)
        ok = [r for r in results if isinstance(r, Job)]
        full = [r for r in results if isinstance(r, ChsError) and r.code == "queue_full"]
        assert len(ok) == 2 and len(full) == 3 and len(engine.queue) == 2
        assert len(list((root / "race").iterdir())) == 2  # refused jobs left no folders

        engine.queue.clear()
        pending = asyncio.create_task(engine.submit({"text": "late"}))
        await asyncio.sleep(0.05)
        await engine.stop()
        with pytest.raises(ChsError) as e:
            await pending
        assert e.value.code == "service_stopped" and not engine.queue
        with pytest.raises(ChsError):
            await engine.submit({})

    asyncio.run(go())


def test_cancel_racing_completion(root):
    async def go():
        engine = EchoEngine(SimpleNamespace(), None, root=root / "cancel-race")
        engine.cancel_grace_s = 1.0
        await engine.start()
        try:
            # it ignores the request and finishes inside the grace period: done wins, files intact
            job = await engine.submit({"text": "x", "delay": 0.2, "stubborn": True})
            while job.status != "running":
                await asyncio.sleep(0.01)
            await engine.cancel(job.id)
            await engine.wait(job, 5)
            assert job.status == "done" and job.cancel_requested and job.error is None and job.files == ["out.txt"]
            # cancelling a finished job changes nothing
            assert (await engine.cancel(job.id)).status == "done"
            await asyncio.sleep(1.1)  # the grace timer must not touch a finished job
            assert job.status == "done"
        finally:
            await engine.stop()

    asyncio.run(go())


def test_worker_recycled_and_finished_subscriptions(root):
    from chs_server.jobs import WorkerRecycled

    err = WorkerRecycled("the worker restarted")
    assert (err.status_code, err.code) == (503, "worker_recycled")

    async def go():
        engine = EchoEngine(SimpleNamespace(), None, root=root / "subs")
        await engine.start()
        try:
            job = await engine.submit({})
            engine.hub.subscribe(job.id)  # never read
            await engine.wait(job, 5)
            assert not engine.hub.subscribers  # it went away with the job's last event
        finally:
            await engine.stop()

    asyncio.run(go())
