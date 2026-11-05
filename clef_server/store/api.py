"""REST routes and the WebSocket upload protocol for the content store.

WebSocket ``/v1/store/ws``: JSON text messages, each with a ``type`` and an optional ``id`` that
is echoed back; file bytes go in binary frames (or base64 in JSON for clients that can't).

Client -> server
    artifact.begin   {title?, source?, meta?, parent_id?, inherit?=true, remove?: [record_id]}
    artifact.resume  {artifact_id}                       reopen an upload cut off by a disconnect
    record.add       {ref?, text | data(base64), kind?, mime?, name?, meta?, replaces?, sha256?}
    record.begin     {ref?, kind?, mime?, name?, size?, meta?, replaces?, sha256?}
      ...binary frames, or record.chunk {data(base64)}...
    record.end       {}                                  files the streamed record
    record.remove    {record_ids: [...]}                 drop inherited records from a revision
    artifact.commit  {count?, records?: [{ref, sha256?, size?}]}
    artifact.abort   {}
    artifact.get     {artifact_id}
    subscribe        {}                                  receive every store event
    ping             {ts?}

Server -> client
    ready, artifact.opened, record.ready, record.stored, record.derived (video frames/soundtrack),
    record.embedded, artifact.complete | artifact.incomplete, artifact.aborted, artifact, ack,
    subscribed, pong, error

``artifact_id`` may be given on any message; it defaults to the artifact this connection opened
most recently. Uploads left open when the connection drops are marked abandoned and can be
picked up again with ``artifact.resume``.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from ..auth import require_api_key, websocket_authorized
from ..errors import ClefError, InputError
from ..services import ServiceStopped
from .core import ContentStore
from .media import BlobWriter, kind_for, resolve_mime

log = logging.getLogger("clef_server.store.ws")
router = APIRouter(prefix="/v1/store", tags=["store"], dependencies=[Depends(require_api_key)])
ws_router = APIRouter()


def get_store(request: Request) -> ContentStore:
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise ServiceStopped("the content store service is switched off")
    return store


# --------------------------------------------------------------------------- REST


@router.get("/stats", summary="Counts, sizes, embedder state")
async def stats(request: Request) -> dict[str, Any]:
    return get_store(request).info()


@router.get("/artifacts", summary="List artifacts, newest first")
async def list_artifacts(request: Request, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                         status: str | None = Query("complete", description="complete | open | abandoned | all"),
                         latest_only: bool = Query(False, description="Hide versions that have a newer revision"),
                         root_id: str | None = Query(None, description="Only this lineage")) -> dict[str, Any]:
    store = get_store(request)
    status_filter = None if status in (None, "", "all") else status
    items = store.db.list_artifacts(limit=limit, offset=offset, status=status_filter, latest_only=latest_only,
                                    root_id=root_id)
    return {"artifacts": items, "total": store.db.count_artifacts(status_filter), "limit": limit, "offset": offset}


@router.post("/artifacts", summary="Upload an artifact in one request (multipart form)")
async def upload_artifact(
    request: Request,
    files: list[UploadFile] = File(default=[], description="Any number of files; each becomes a record"),
    text: list[str] = Form(default=[], description="Any number of text records"),
    title: str | None = Form(None),
    source: str | None = Form(None),
    meta: str | None = Form(None, description="JSON object"),
    parent_id: str | None = Form(None, description="Revise this artifact: the new one inherits its records"),
    inherit: bool = Form(True),
    remove: str | None = Form(None, description="Comma-separated record ids to drop from the inherited set"),
) -> dict[str, Any]:
    store = get_store(request)
    try:
        meta_obj = json.loads(meta) if meta else None
    except ValueError:
        raise InputError("meta must be a JSON object") from None
    if not files and not [t for t in text if t] and not parent_id:
        raise InputError("send at least one file or text field")
    artifact = store.begin(parent_id=parent_id or None, title=title, source=source, meta=meta_obj, inherit=inherit,
                           remove=[r.strip() for r in (remove or "").split(",") if r.strip()])
    try:
        for index, value in enumerate(t for t in text if t):
            await store.add_text(artifact["id"], value, ref=f"text-{index}")
        for upload in files:
            writer = store.new_writer()
            try:
                while chunk := await upload.read(1 << 20):
                    await asyncio.to_thread(writer.write, chunk)
            except BaseException:
                writer.discard()
                raise
            await store.add_blob(artifact["id"], writer, mime=upload.content_type, name=upload.filename,
                                 ref=upload.filename)
        result = await store.commit(artifact["id"])
    except BaseException:
        store.abort(artifact["id"])
        raise
    if not result["ok"]:
        store.abort(artifact["id"])
        raise InputError(f"upload incomplete: {result['problems']}")
    return result["artifact"]


@router.get("/artifacts/{artifact_id}", summary="An artifact with its records, lineage and children")
async def get_artifact(request: Request, artifact_id: str) -> dict[str, Any]:
    return get_store(request).artifact_view(artifact_id)


@router.get("/artifacts/{artifact_id}/diff", summary="What changed against the parent (or ?against=)")
async def diff_artifact(request: Request, artifact_id: str, against: str | None = None) -> dict[str, Any]:
    return get_store(request).diff(artifact_id, against)


@router.get("/records/{record_id}", summary="One record's metadata (?embedding=true adds the vector)")
async def get_record(request: Request, record_id: str, embedding: bool = False) -> dict[str, Any]:
    store = get_store(request)
    record = store.db.record(record_id, embedding=embedding) if embedding else store.record(record_id)
    if record is None:
        store.record(record_id)  # raises 404
    view = store.record_view(record)
    if embedding and record.get("embedding"):
        import numpy as np

        view["embedding"] = np.frombuffer(record["embedding"], dtype=np.float32).round(6).tolist()
    view["artifacts"] = store.db.record_artifacts(record_id)
    return view


@router.get("/records/{record_id}/content", summary="Download a record's content")
async def record_content(request: Request, record_id: str, download: bool = False):
    store = get_store(request)
    record = store.record(record_id)
    path = store.path_of(record)
    if path is None:
        return PlainTextResponse(record.get("content") or "", media_type=f"{record['mime']}; charset=utf-8")
    if not path.exists():
        raise ClefError(f"file for record {record_id} is missing from the store folder")
    filename = record.get("name") or path.name
    return FileResponse(path, media_type=record["mime"], filename=filename if download else None,
                        headers={"Cache-Control": "private, max-age=31536000, immutable"})


class SearchRequest(BaseModel):
    text: str = Field(..., min_length=1, description="What to look for")
    k: int = Field(10, ge=1, le=200)
    kinds: list[str] | None = Field(None, description="Only these record kinds, e.g. [\"image\", \"video_frame\"]")
    latest_only: bool = Field(False, description="Skip records that only belong to superseded versions")


@router.post("/search", summary="Semantic search with a text query")
async def search(request: Request, body: SearchRequest) -> dict[str, Any]:
    return await get_store(request).search(text=body.text, k=body.k, kinds=body.kinds, latest_only=body.latest_only)


@router.post("/search/file", summary="Semantic search with an image, audio or video as the query")
async def search_file(request: Request, file: UploadFile = File(...), k: int = Form(10),
                      kinds: str | None = Form(None, description="Comma-separated"),
                      latest_only: bool = Form(False)) -> dict[str, Any]:
    store = get_store(request)
    data = await file.read()
    mime = resolve_mime(file.content_type, file.filename, data[:64])
    kind = kind_for(mime)
    if kind not in ("image", "audio", "video"):
        raise InputError(f"query file must be an image, audio or video (got {mime})")
    tmp_dir = store.dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=Path(file.filename or "q").suffix, delete=False) as handle:
        handle.write(data)
    try:
        return await store.search(media=(kind, handle.name), k=k, latest_only=latest_only,
                                  kinds=[x.strip() for x in (kinds or "").split(",") if x.strip()] or None)
    finally:
        Path(handle.name).unlink(missing_ok=True)


@router.post("/embeddings/retry", summary="Queue every record whose embedding failed again")
async def retry_embeddings(request: Request) -> dict[str, Any]:
    return {"requeued": get_store(request).retry_failed()}


# --------------------------------------------------------------------------- WebSocket


class _Upload:
    def __init__(self, artifact_id: str, writer: BlobWriter, msg: dict[str, Any]) -> None:
        self.artifact_id = artifact_id
        self.writer = writer
        self.msg = msg


class StoreConnection:
    def __init__(self, websocket: WebSocket, store: ContentStore) -> None:
        self.ws = websocket
        self.store = store
        self.artifacts: list[str] = []  # opened by this connection, most recent last
        self.records: set[str] = set()
        self.upload: _Upload | None = None
        self.subscribed = False
        self.send_lock = asyncio.Lock()
        self.events = store.subscribe()
        self.forwarder: asyncio.Task | None = None

    async def send(self, message: dict[str, Any]) -> None:
        async with self.send_lock:
            await self.ws.send_text(json.dumps(message, ensure_ascii=False, default=str))

    async def reply(self, msg: dict[str, Any], type_: str, **data: Any) -> None:
        out = {"type": type_, **data}
        if msg.get("id") is not None:
            out["id"] = msg["id"]
        await self.send(out)

    def artifact_id(self, msg: dict[str, Any]) -> str:
        artifact_id = msg.get("artifact_id") or (self.artifacts[-1] if self.artifacts else None)
        if not artifact_id:
            raise InputError("no artifact: send artifact.begin first, or give artifact_id")
        return artifact_id

    async def forward_events(self) -> None:
        while True:
            event = await self.events.get()
            if event.get("type") == "store.closed":
                await self.send({"type": "error", "error": {"code": "service_stopped",
                                                            "message": "the content store was switched off"}})
                await self.ws.close(code=1012)
                return
            mine = event.get("artifact_id") in self.artifacts or event.get("record_id") in self.records
            if event.get("type") in ("artifact.opened", "record.stored", "artifact.complete") and not self.subscribed:
                continue  # the uploader already got these as direct replies
            if mine or self.subscribed:
                if event.get("type") == "record.derived":
                    self.records.update(r["id"] for r in event.get("derived", []))
                await self.send(event)

    def _stored(self, record: dict[str, Any]) -> dict[str, Any]:
        self.records.add(record["id"])
        return self.store.record_view(record, full_text=False)

    async def handle(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        store = self.store
        if kind == "ping":
            await self.reply(msg, "pong", ts=msg.get("ts"))
        elif kind == "subscribe":
            self.subscribed = bool(msg.get("all", True))
            await self.reply(msg, "subscribed", all=self.subscribed)
        elif kind == "artifact.begin":
            artifact = store.begin(parent_id=msg.get("parent_id"), title=msg.get("title"), source=msg.get("source"),
                                   meta=msg.get("meta"), inherit=msg.get("inherit", True), remove=msg.get("remove") or [])
            self.artifacts.append(artifact["id"])
            inherited = [r["id"] for r in store.db.members(artifact["id"])]
            await self.reply(msg, "artifact.opened", artifact_id=artifact["id"], version=artifact["version"],
                             parent_id=artifact["parent_id"], root_id=artifact["root_id"], inherited=inherited)
        elif kind == "artifact.resume":
            artifact = store.resume(msg.get("artifact_id") or "")
            if artifact["id"] in self.artifacts:
                self.artifacts.remove(artifact["id"])
            self.artifacts.append(artifact["id"])
            members = store.db.members(artifact["id"])
            await self.reply(msg, "artifact.opened", artifact_id=artifact["id"], version=artifact["version"],
                             parent_id=artifact["parent_id"], root_id=artifact["root_id"], resumed=True,
                             records=[{"ref": r.get("ref"), "record_id": r["id"], "sha256": r["sha256"]} for r in members])
        elif kind == "record.add":
            artifact_id = self.artifact_id(msg)
            if "text" in msg and msg.get("data") is None:
                if not isinstance(msg["text"], str):
                    raise InputError("text must be a string")
                record = await store.add_text(artifact_id, msg["text"], name=msg.get("name"), ref=msg.get("ref"),
                                              meta=msg.get("meta"), replaces=msg.get("replaces"),
                                              mime=msg.get("mime") or "text/plain")
            else:
                try:
                    data = base64.b64decode(msg.get("data") or "", validate=True)
                except (binascii.Error, ValueError):
                    raise InputError("data must be base64") from None
                record = await store.add_bytes(artifact_id, data, mime=msg.get("mime"), name=msg.get("name"),
                                               kind=msg.get("kind"), ref=msg.get("ref"), meta=msg.get("meta"),
                                               replaces=msg.get("replaces"), expect_sha256=msg.get("sha256"))
            await self.reply(msg, "record.stored", ref=msg.get("ref"), record=self._stored(record))
        elif kind == "record.begin":
            artifact_id = self.artifact_id(msg)
            store._check_open(artifact_id)
            if self.upload is not None:
                raise InputError("a record upload is already in progress; send record.end first")
            self.upload = _Upload(artifact_id, store.new_writer(), msg)
            await self.reply(msg, "record.ready", ref=msg.get("ref"))
        elif kind == "record.chunk":
            if self.upload is None:
                raise InputError("record.chunk without record.begin")
            try:
                await self.write(base64.b64decode(msg.get("data") or "", validate=True))
            except (binascii.Error, ValueError):
                raise InputError("data must be base64") from None
            if msg.get("ack"):
                await self.reply(msg, "ack", received=self.upload.writer.size)
        elif kind == "record.end":
            upload, self.upload = self.upload, None
            if upload is None:
                raise InputError("record.end without record.begin")
            m = upload.msg
            expected = m.get("size")
            if expected is not None and int(expected) != upload.writer.size:
                upload.writer.discard()
                raise InputError(f"size mismatch: expected {expected} bytes, received {upload.writer.size}")
            record = await store.add_blob(upload.artifact_id, upload.writer, mime=m.get("mime"), name=m.get("name"),
                                          kind=m.get("kind"), ref=m.get("ref"), meta=m.get("meta"),
                                          replaces=m.get("replaces"), expect_sha256=m.get("sha256"))
            await self.reply(msg, "record.stored", ref=m.get("ref"), record=self._stored(record))
        elif kind == "record.remove":
            removed = store.remove(self.artifact_id(msg), list(msg.get("record_ids") or []))
            await self.reply(msg, "ack", removed=removed)
        elif kind == "artifact.commit":
            artifact_id = self.artifact_id(msg)
            if self.upload is not None and self.upload.artifact_id == artifact_id:
                raise InputError("a record upload is still in progress; send record.end first")
            result = await store.commit(artifact_id, {"count": msg.get("count"), "records": msg.get("records")})
            if result["ok"]:
                await self.reply(msg, "artifact.complete", artifact_id=artifact_id, artifact=result["artifact"])
            else:
                await self.reply(msg, "artifact.incomplete", artifact_id=artifact_id, problems=result["problems"],
                                 received=result["received"])
        elif kind == "artifact.abort":
            artifact_id = self.artifact_id(msg)
            store.abort(artifact_id)
            if artifact_id in self.artifacts:
                self.artifacts.remove(artifact_id)
            await self.reply(msg, "artifact.aborted", artifact_id=artifact_id)
        elif kind == "artifact.get":
            await self.reply(msg, "artifact", artifact=store.artifact_view(self.artifact_id(msg)))
        else:
            raise InputError(f"unknown message type {kind!r}")

    async def write(self, data: bytes) -> None:
        try:
            await asyncio.to_thread(self.upload.writer.write, data)
        except ValueError as exc:
            self.upload.writer.discard()
            self.upload = None
            raise InputError(str(exc)) from None

    async def run(self) -> None:
        store = self.store
        await self.send({"type": "ready", "protocol": 1, "embedder": store.embedder.info(),
                         "limits": {"inline_max_bytes": store.settings.store_inline_max_bytes,
                                    "max_record_bytes": store.settings.store_max_record_bytes}})
        self.forwarder = asyncio.create_task(self.forward_events())
        while True:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1000))
            if message.get("bytes") is not None:
                if self.upload is None:
                    await self.send({"type": "error", "error": {"code": "invalid_request",
                                                                "message": "binary frame without record.begin"}})
                    continue
                try:
                    await self.write(message["bytes"])
                except ClefError as exc:
                    await self.send({"type": "error", "error": exc.to_dict()})
                continue
            raw = message.get("text") or ""
            try:
                msg = json.loads(raw)
                if not isinstance(msg, dict):
                    raise ValueError
            except ValueError:
                await self.send({"type": "error", "error": {"code": "invalid_json", "message": "messages must be JSON objects"}})
                continue
            try:
                await self.handle(msg)
            except ClefError as exc:
                await self.reply(msg, "error", error=exc.to_dict())
            except Exception as exc:  # noqa: BLE001
                log.exception("store websocket handler failed")
                await self.reply(msg, "error", error={"code": "internal_error", "message": str(exc)})

    def close(self) -> None:
        if self.forwarder:
            self.forwarder.cancel()
        self.store.unsubscribe(self.events)
        if self.upload is not None:
            self.upload.writer.discard()
        for artifact_id in self.artifacts:
            try:
                artifact = self.store.db.artifact(artifact_id)
                if artifact and artifact["status"] == "open":
                    self.store.abort(artifact_id)
                    log.info("upload %s left open by a closed connection; marked abandoned (artifact.resume to continue)",
                             artifact_id)
            except Exception:  # noqa: BLE001
                pass


@ws_router.websocket("/v1/store/ws")
async def store_websocket(websocket: WebSocket) -> None:
    if not websocket_authorized(websocket):
        await websocket.close(code=4401, reason="missing or invalid API key")
        return
    store = getattr(websocket.app.state, "store", None)
    if store is None:
        await websocket.accept()
        await websocket.send_text(json.dumps({"type": "error", "error": {
            "code": "service_stopped", "message": "the content store service is switched off"}}))
        await websocket.close(code=1013)
        return
    await websocket.accept()
    connection = StoreConnection(websocket, store)
    try:
        await connection.run()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        connection.close()
