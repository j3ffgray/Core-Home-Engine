"""ContentStore: ingest, versioning, commit checks, diffs and search, shared by REST and WebSocket."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..errors import ClefError, InputError
from .db import StoreDB
from .embed import EmbedWorker, make_embedder
from .media import (BlobWriter, ext_for, extract_video, find_ffmpeg, image_size, kind_for, resolve_mime,
                    store_bytes)

log = logging.getLogger("clef_server.store")


class StoreError(ClefError):
    status_code = 400
    code = "store_error"


class NotFound(ClefError):
    status_code = 404
    code = "not_found"


class EmbedderNotReady(ClefError):
    status_code = 503
    code = "embedder_not_ready"


class ContentStore:
    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.dir: Path = settings.store_path
        self.db: StoreDB | None = None
        self.embedder = make_embedder(settings)
        self.worker: EmbedWorker | None = None
        self.ffmpeg: str | None = None
        self.started_at = time.time()
        self._listeners: set[asyncio.Queue] = set()
        self._work: dict[str, set[asyncio.Task]] = {}  # artifact -> background video jobs
        self._search_cache: tuple[Any, list[str], list[str], np.ndarray] | None = None

    # ------------------------------------------------------------------ lifecycle

    async def open(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "blobs").mkdir(exist_ok=True)
        self.db = await asyncio.to_thread(StoreDB, self.dir / "store.db")
        stale = self.db.abandon_stale()
        if stale:
            log.info("marked %d unfinished upload(s) from the last run as abandoned", stale)
        self.ffmpeg = find_ffmpeg(self.settings.store_ffmpeg)
        if not self.ffmpeg and (self.settings.store_video_frames or self.settings.store_video_audio):
            log.warning("ffmpeg not found: videos are stored and embedded whole, but frames and soundtracks "
                        "are not extracted. pip install imageio-ffmpeg, or set CLEF_STORE_FFMPEG")
        if hasattr(self.embedder, "ffmpeg"):
            self.embedder.ffmpeg = self.ffmpeg
            self.embedder.tmp_dir = str(self.dir / "tmp")
            (self.dir / "tmp").mkdir(exist_ok=True)
        self.worker = EmbedWorker(self, self.embedder, self.settings.store_embed_batch)
        self.worker.on_result = self._embedded
        await self.worker.start()
        log.info("content store open at %s (embedder: %s)", self.dir, self.embedder.name)

    async def close(self) -> None:
        for tasks in self._work.values():
            for task in tasks:
                task.cancel()
        if self.worker:
            await self.worker.stop()
        if self.db:
            self.db.close()
        self._broadcast({"type": "store.closed"})

    # ------------------------------------------------------------------ events

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._listeners.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._listeners.discard(queue)

    def _broadcast(self, event: dict[str, Any]) -> None:
        for queue in list(self._listeners):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass

    def _embedded(self, record_id: str, status: str, error: str | None) -> None:
        self._broadcast({"type": "record.embedded", "record_id": record_id, "status": status, "error": error})

    # ------------------------------------------------------------------ views

    def path_of(self, record: dict[str, Any]) -> Path | None:
        return (self.dir / record["blob"]).resolve() if record.get("blob") else None

    def record_view(self, record: dict[str, Any], *, full_text: bool = True) -> dict[str, Any]:
        view = {k: v for k, v in record.items() if k not in ("embedding", "blob", "position")}
        view["url"] = f"/v1/store/records/{record['id']}/content"
        path = self.path_of(record)
        view["path"] = str(path) if path else None
        if not full_text and isinstance(view.get("content"), str) and len(view["content"]) > 600:
            view["content"] = view["content"][:600]
            view["content_truncated"] = True
        return view

    def _artifact(self, artifact_id: str) -> dict[str, Any]:
        artifact = self.db.artifact(artifact_id)
        if artifact is None:
            raise NotFound(f"no artifact {artifact_id}")
        return artifact

    def artifact_view(self, artifact_id: str, *, records: bool = True) -> dict[str, Any]:
        artifact = self._artifact(artifact_id)
        out = dict(artifact)
        if records:
            out["records"] = [self.record_view(r, full_text=False) for r in self.db.members(artifact_id)]
        out["lineage"] = self.db.lineage(artifact_id)
        out["children"] = self.db.children(artifact_id)
        return out

    def record(self, record_id: str) -> dict[str, Any]:
        record = self.db.record(record_id)
        if record is None:
            raise NotFound(f"no record {record_id}")
        return record

    def diff(self, artifact_id: str, against: str | None = None) -> dict[str, Any]:
        artifact = self._artifact(artifact_id)
        base_id = against or artifact["parent_id"]
        new = {r["id"]: r for r in self.db.members(artifact_id)}
        old = {r["id"]: r for r in self.db.members(base_id)} if base_id else {}
        if base_id:
            self._artifact(base_id)
        replaced = {r["replaces"]: r for r in new.values() if r.get("replaces") and r["replaces"] in old}
        view = lambda r: self.record_view(r, full_text=False)  # noqa: E731
        return {
            "artifact_id": artifact_id,
            "against": base_id,
            "added": [view(r) for rid, r in new.items() if rid not in old and r.get("replaces") not in old],
            "modified": [{"old": view(old[o]), "new": view(n)} for o, n in replaced.items()],
            "removed": [view(r) for rid, r in old.items() if rid not in new and rid not in replaced],
            "unchanged": [view(r) for rid, r in new.items() if rid in old],
        }

    # ------------------------------------------------------------------ ingest

    def begin(self, *, parent_id: str | None = None, title: str | None = None, source: str | None = None,
              meta: dict[str, Any] | None = None, inherit: bool = True, remove: Iterable[str] = ()) -> dict[str, Any]:
        try:
            artifact = self.db.create_artifact(parent_id=parent_id, title=title, source=source, meta=meta,
                                               inherit=inherit, remove=remove)
        except KeyError:
            raise NotFound(f"no artifact {parent_id}") from None
        except ValueError as exc:
            raise StoreError(str(exc)) from None
        self._broadcast({"type": "artifact.opened", "artifact_id": artifact["id"], "parent_id": parent_id})
        return artifact

    def resume(self, artifact_id: str) -> dict[str, Any]:
        artifact = self._artifact(artifact_id)
        if artifact["status"] == "complete":
            raise StoreError("artifact is already committed; revise it with parent_id instead")
        if artifact["status"] == "abandoned":
            self.db.set_status(artifact_id, "open")
        return self._artifact(artifact_id)

    def _embed_status(self, kind: str) -> str:
        if self.embedder.name == "none":
            return "skipped"
        return "pending" if self.embedder.handles(kind) else "skipped"

    def _add(self, artifact_id: str, **fields: Any) -> dict[str, Any]:
        fields.setdefault("embed_status", self._embed_status(fields["kind"]))
        try:
            record = self.db.add_record(artifact_id, **fields)
        except KeyError:
            raise NotFound(f"no artifact {artifact_id}") from None
        except ValueError as exc:
            raise StoreError(str(exc)) from None
        if record["embed_status"] == "pending" and self.worker:
            self.worker.enqueue(record["id"])
        self._broadcast({"type": "record.stored", "artifact_id": artifact_id, "record": self.record_view(record, full_text=False)})
        return record

    def _check_open(self, artifact_id: str) -> None:
        status = self._artifact(artifact_id)["status"]
        if status != "open":
            raise StoreError(f"artifact is {status}; records can only be added while it is open")

    async def add_text(self, artifact_id: str, text: str, *, name: str | None = None, ref: str | None = None,
                       meta: dict[str, Any] | None = None, replaces: str | None = None,
                       mime: str = "text/plain") -> dict[str, Any]:
        self._check_open(artifact_id)
        data = text.encode("utf-8")
        sha = hashlib.sha256(data).hexdigest()
        content, blob = text, None
        if len(data) > self.settings.store_inline_max_bytes:
            content = None
            blob, sha, _ = await asyncio.to_thread(store_bytes, self.dir, data, ".txt", self.settings.store_max_record_bytes)
        return self._add(artifact_id, kind="text", mime=mime, size=len(data), sha256=sha, name=name, content=content,
                         blob=blob, ref=ref, meta=meta, replaces=replaces)

    def new_writer(self) -> BlobWriter:
        return BlobWriter(self.dir, self.settings.store_max_record_bytes)

    async def add_bytes(self, artifact_id: str, data: bytes, **kwargs: Any) -> dict[str, Any]:
        writer = self.new_writer()
        try:
            await asyncio.to_thread(writer.write, data)
        except BaseException:
            writer.discard()
            raise
        return await self.add_blob(artifact_id, writer, **kwargs)

    async def add_blob(self, artifact_id: str, writer: BlobWriter, *, mime: str | None = None,
                       name: str | None = None, kind: str | None = None, ref: str | None = None,
                       meta: dict[str, Any] | None = None, replaces: str | None = None,
                       expect_sha256: str | None = None) -> dict[str, Any]:
        """File a finished upload as a record. Videos get frames/soundtrack extracted in the background."""
        try:
            self._check_open(artifact_id)
            if writer.size == 0:
                raise InputError("empty record")
            mime = resolve_mime(mime, name, writer.head)
            kind = kind_for(mime, kind)
            if expect_sha256 and writer.hash.hexdigest() != expect_sha256.lower():
                raise StoreError(f"sha256 mismatch: received {writer.hash.hexdigest()}")
            blob, sha, size = await asyncio.to_thread(writer.finish, ext_for(mime, name))
        except BaseException:
            writer.discard()
            raise
        meta = dict(meta or {})
        content = None
        path = self.dir / blob
        if kind in ("image", "video_frame"):
            meta.update(await asyncio.to_thread(image_size, path))
        elif kind == "text" and size <= self.settings.store_inline_max_bytes:
            content = await asyncio.to_thread(path.read_text, "utf-8", "replace")
        record = self._add(artifact_id, kind=kind, mime=mime, size=size, sha256=sha, name=name, content=content,
                           blob=blob, ref=ref, meta=meta, replaces=replaces)
        if kind == "video" and self.ffmpeg and (self.settings.store_video_frames or self.settings.store_video_audio):
            task = asyncio.create_task(self._derive_video(artifact_id, record))
            jobs = self._work.setdefault(artifact_id, set())
            jobs.add(task)
            task.add_done_callback(jobs.discard)
        return record

    async def _derive_video(self, artifact_id: str, video: dict[str, Any]) -> None:
        s = self.settings
        started = time.perf_counter()
        try:
            extracted = await asyncio.to_thread(
                extract_video, self.ffmpeg, self.dir / video["blob"], interval_s=s.store_frame_interval_s,
                max_frames=s.store_max_frames, frames=s.store_video_frames, audio=s.store_video_audio,
                tmp_root=self.dir / "tmp")
        except Exception as exc:  # noqa: BLE001
            log.warning("video processing failed for %s: %s", video["id"], exc)
            self._broadcast({"type": "record.derived", "artifact_id": artifact_id, "record_id": video["id"],
                             "derived": [], "notes": [str(exc)]})
            return
        derived = []
        try:
            for path, seconds in extracted.frames:
                data = await asyncio.to_thread(path.read_bytes)
                blob, sha, size = await asyncio.to_thread(store_bytes, self.dir, data, ".jpg", s.store_max_record_bytes)
                meta = {"t_s": seconds, **await asyncio.to_thread(image_size, self.dir / blob)}
                derived.append(self._add(artifact_id, kind="video_frame", mime="image/jpeg", size=size, sha256=sha,
                                         name=f"{video.get('name') or 'video'} @ {seconds:g}s", blob=blob,
                                         derived_from=video["id"], meta=meta))
            if extracted.audio:
                data = await asyncio.to_thread(extracted.audio.read_bytes)
                blob, sha, size = await asyncio.to_thread(store_bytes, self.dir, data, ".wav", s.store_max_record_bytes)
                derived.append(self._add(artifact_id, kind="audio", mime="audio/wav", size=size, sha256=sha,
                                         name=f"{video.get('name') or 'video'} (soundtrack)", blob=blob,
                                         derived_from=video["id"], meta={"soundtrack": True, "sample_rate": 16000}))
        except ClefError as exc:  # artifact was aborted meanwhile
            extracted.notes.append(exc.message)
        finally:
            extracted.cleanup()
        log.info("video %s: %d frame(s)%s in %.1fs", video["id"], len(extracted.frames),
                 " + soundtrack" if extracted.audio else "", time.perf_counter() - started)
        self._broadcast({"type": "record.derived", "artifact_id": artifact_id, "record_id": video["id"],
                         "derived": [self.record_view(r, full_text=False) for r in derived], "notes": extracted.notes})

    async def settle(self, artifact_id: str) -> None:
        """Wait for background video processing of this artifact to finish."""
        while self._work.get(artifact_id):
            await asyncio.gather(*list(self._work[artifact_id]), return_exceptions=True)
        self._work.pop(artifact_id, None)

    def remove(self, artifact_id: str, record_ids: list[str]) -> int:
        self._check_open(artifact_id)
        return self.db.remove_members(artifact_id, record_ids)

    async def commit(self, artifact_id: str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
        """Check what arrived against the client's manifest, then seal the artifact.

        ``manifest`` (all optional): ``{"count": n, "records": [{"ref", "sha256", "size"}]}`` describing
        the records the client sent in this upload (not inherited ones, not derived frames). On a
        mismatch nothing is sealed: the reply lists what's missing so the client can resend it.
        """
        self._check_open(artifact_id)
        await self.settle(artifact_id)
        members = self.db.members(artifact_id)
        uploaded = [r for r in members if r["artifact_id"] == artifact_id and not r.get("derived_from")]
        manifest = manifest or {}
        problems: dict[str, Any] = {}
        if manifest.get("count") is not None and int(manifest["count"]) != len(uploaded):
            problems["count"] = {"expected": int(manifest["count"]), "received": len(uploaded)}
        listed = manifest.get("records") or []
        if listed:
            by_ref = {r["ref"]: r for r in uploaded if r.get("ref")}
            missing, mismatched = [], []
            for entry in listed:
                ref = entry.get("ref")
                record = by_ref.get(ref) if ref is not None else None
                if record is None and entry.get("sha256"):
                    record = next((r for r in uploaded if r["sha256"] == entry["sha256"].lower()), None)
                if record is None:
                    missing.append(ref or entry.get("sha256"))
                    continue
                if entry.get("sha256") and entry["sha256"].lower() != record["sha256"]:
                    mismatched.append({"ref": ref, "field": "sha256", "expected": entry["sha256"], "received": record["sha256"]})
                if entry.get("size") is not None and int(entry["size"]) != record["size"]:
                    mismatched.append({"ref": ref, "field": "size", "expected": int(entry["size"]), "received": record["size"]})
            listed_refs = {e.get("ref") for e in listed}
            unexpected = [r["ref"] for r in uploaded if r.get("ref") and r["ref"] not in listed_refs]
            if missing:
                problems["missing"] = missing
            if mismatched:
                problems["mismatched"] = mismatched
            if unexpected:
                problems["unexpected"] = unexpected
        if not members:
            problems["empty"] = True
        if problems:
            return {"ok": False, "artifact_id": artifact_id, "problems": problems,
                    "received": [{"ref": r.get("ref"), "record_id": r["id"], "sha256": r["sha256"], "size": r["size"]}
                                 for r in uploaded]}
        manifest_sha = hashlib.sha256("\n".join(sorted(r["sha256"] for r in members)).encode()).hexdigest()
        self.db.set_status(artifact_id, "complete", manifest=manifest_sha)
        view = self.artifact_view(artifact_id)
        self._broadcast({"type": "artifact.complete", "artifact_id": artifact_id, "parent_id": view["parent_id"],
                         "records": len(view["records"])})
        log.info("artifact %s v%d committed with %d record(s)", artifact_id, view["version"], len(view["records"]))
        return {"ok": True, "artifact": view}

    def abort(self, artifact_id: str) -> None:
        artifact = self._artifact(artifact_id)
        if artifact["status"] == "open":
            for task in self._work.pop(artifact_id, set()):
                task.cancel()
            self.db.set_status(artifact_id, "abandoned")
            self._broadcast({"type": "artifact.abandoned", "artifact_id": artifact_id})

    # ------------------------------------------------------------------ embeddings / search

    def embed_input(self, record: dict[str, Any]) -> Any:
        if record["kind"] == "text":
            if record.get("content") is not None:
                return record["content"]
            return (self.dir / record["blob"]).read_text("utf-8", "replace")
        return str(self.dir / record["blob"])

    def retry_failed(self) -> int:
        count = self.db.reset_embeddings(status="error")
        if count and self.worker:
            for record_id in self.db.pending():
                self.worker.enqueue(record_id)
        return count

    def _matrix(self, kinds: list[str]) -> tuple[list[str], list[str], np.ndarray]:
        key = (self.db.version, self.embedder.name, tuple(sorted(kinds)))
        if self._search_cache and self._search_cache[0] == key:
            return self._search_cache[1], self._search_cache[2], self._search_cache[3]
        rows = self.db.vectors(self.embedder.name, self.embedder.dim, kinds)
        ids = [r["id"] for r in rows]
        row_kinds = [r["kind"] for r in rows]
        matrix = (np.frombuffer(b"".join(r["embedding"] for r in rows), dtype=np.float32).reshape(len(rows), -1)
                  if rows else np.zeros((0, self.embedder.dim), dtype=np.float32))
        self._search_cache = (key, ids, row_kinds, matrix)
        return ids, row_kinds, matrix

    async def search(self, *, text: str | None = None, media: tuple[str, str] | None = None, k: int = 10,
                     kinds: list[str] | None = None, latest_only: bool = False) -> dict[str, Any]:
        if self.embedder.state != "ready" or self.worker is None:
            raise EmbedderNotReady(f"embedder is {self.embedder.state}"
                            + (f": {self.embedder.error}" if self.embedder.error else ""))
        started = time.perf_counter()
        if media:
            kind, path = media
            if not self.embedder.handles(kind):
                raise InputError(f"this embedder does not handle {kind}")
            query = await self.worker.embed_media(kind, path)
        elif text:
            query = await self.worker.embed_query(text)
        else:
            raise InputError("give a text query or a file")
        embed_ms = (time.perf_counter() - started) * 1000
        ids, row_kinds, matrix = await asyncio.to_thread(self._matrix, kinds or [])
        hits = []
        if len(ids):
            scores = matrix @ np.asarray(query, dtype=np.float32)
            order = np.argsort(-scores)
            for index in order:
                record = self.db.record(ids[index])
                if record is None:
                    continue
                artifacts = self.db.record_artifacts(record["id"])
                if latest_only:
                    artifacts = [a for a in artifacts if not any(c["status"] == "complete" for c in self.db.children(a))]
                    if not artifacts:
                        continue
                hits.append({"score": round(float(scores[index]), 5), "record": self.record_view(record, full_text=False),
                             "artifacts": artifacts})
                if len(hits) >= k:
                    break
        return {"embedder": self.embedder.name, "searched": len(ids), "embed_ms": round(embed_ms, 1),
                "total_ms": round((time.perf_counter() - started) * 1000, 1), "hits": hits}

    # ------------------------------------------------------------------ info

    def info(self) -> dict[str, Any]:
        stats = self.db.stats() if self.db else {}
        return {
            "dir": str(self.dir.resolve()),
            "ffmpeg": self.ffmpeg,
            "video_frames": bool(self.ffmpeg and self.settings.store_video_frames),
            "video_audio": bool(self.ffmpeg and self.settings.store_video_audio),
            "frame_interval_s": self.settings.store_frame_interval_s,
            "inline_max_bytes": self.settings.store_inline_max_bytes,
            "embedder": self.worker.info() if self.worker else self.embedder.info(),
            "processing_videos": sum(len(t) for t in self._work.values()),
            **stats,
        }
