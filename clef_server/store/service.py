"""The content store as a switchable service."""

from __future__ import annotations

from typing import Any

from ..services import Service
from .core import ContentStore


class StoreService(Service):
    id = "store"
    name = "Content store"
    description = ("Stores incoming text, images, audio and video as versioned artifacts in SQLite, and embeds "
                   "every record locally with EmbeddingGemma 2 for search. Upload over WebSocket or REST.")
    ui = "/ui/store"
    loggers = ("clef_server.store",)
    endpoints = [
        {"method": "WS", "path": "/v1/store/ws", "about": "streaming upload protocol"},
        {"method": "POST", "path": "/v1/store/artifacts", "about": "one-shot multipart upload"},
        {"method": "GET", "path": "/v1/store/artifacts", "about": "list artifacts"},
        {"method": "GET", "path": "/v1/store/artifacts/{id}", "about": "records, lineage, children"},
        {"method": "GET", "path": "/v1/store/artifacts/{id}/diff", "about": "changes vs the parent version"},
        {"method": "GET", "path": "/v1/store/records/{id}/content", "about": "download a record"},
        {"method": "POST", "path": "/v1/store/search", "about": "semantic search (text or file)"},
    ]

    def default_enabled(self) -> bool:
        return self.settings.store_enabled

    async def _start(self) -> None:
        store = ContentStore(self.settings)
        await store.open()
        self.app.state.store = store

    async def _stop(self) -> None:
        store = getattr(self.app.state, "store", None)
        self.app.state.store = None
        if store is not None:
            await store.close()

    def health(self) -> tuple[str, str]:
        store = getattr(self.app.state, "store", None)
        if store is None:
            return "error", "not open"
        embedder = store.embedder
        stats = store.db.stats()
        artifacts = stats["artifacts"].get("complete", 0)
        pending = stats["embeddings"].get("pending", 0)
        base = f"{artifacts} artifact{'s' if artifacts != 1 else ''}"
        if embedder.name == "none":
            return "ok", f"{base} · embeddings off"
        if embedder.state == "error":
            return "warn", f"{base} · embedder failed: {embedder.error}"
        if embedder.state != "ready":
            return "busy", f"{base} · loading embedder…"
        if pending:
            return "busy", f"{base} · embedding {pending}…"
        return "ok", f"{base} · {embedder.name}"

    def details(self) -> dict[str, Any]:
        store = getattr(self.app.state, "store", None)
        return store.info() if store is not None else {}
