"""WebSocket event protocol at ``/v1/ws``.

Every message is a JSON object with a ``type`` and an optional client ``id`` that is echoed
back. Each connection owns a session holding ``context``, ``questions`` and default
``settings`` so a client can push context once and fire many quick ``decide`` events.

Client -> server
    session.configure  {settings}
    session.get
    context.set        {context}
    context.append     {context, separator?}
    context.clear
    questions.set      {questions}
    questions.add      {questions}
    questions.remove   {ids: [..]}
    decide             {context?, questions?, images?, videos?, settings?}
    ping               {ts?}

Server -> client
    ready, status, ack, session, decision, error, pong
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from . import __version__
from .auth import websocket_authorized
from .errors import ClefError, InputError
from .schemas import DecideSettings, validate_questions, validate_settings
from .service import run_decision

log = logging.getLogger("clef_server.ws")
router = APIRouter()


@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    context: Any = None
    questions: dict[str, dict[str, Any]] = field(default_factory=dict)
    settings: DecideSettings = field(default_factory=DecideSettings)

    def describe(self) -> dict[str, Any]:
        return {
            "session_id": self.id,
            "context": self.context,
            "questions": self.questions,
            "settings": self.settings.model_dump(),
        }


def _append(current: Any, addition: Any, separator: str) -> Any:
    if current is None or current == "":
        return addition
    if isinstance(current, str) and isinstance(addition, str):
        return f"{current}{separator}{addition}"
    if isinstance(current, dict) and isinstance(addition, dict):
        return {**current, **addition}
    if isinstance(current, list):
        return current + (addition if isinstance(addition, list) else [addition])
    raise InputError("cannot append: context and addition must both be strings, objects, or the context a list")


class Connection:
    def __init__(self, websocket: WebSocket) -> None:
        self.ws = websocket
        self.app = websocket.app
        self.settings = websocket.app.state.settings
        self.session = Session()
        self.send_lock = asyncio.Lock()
        self.tasks: set[asyncio.Task] = set()
        self.inflight = asyncio.Semaphore(self.settings.ws_max_inflight)

    @property
    def engine(self):
        # Looked up on every use: the Clef service can be stopped and restarted at runtime.
        return self.app.state.engine

    async def send(self, message: dict[str, Any]) -> None:
        async with self.send_lock:
            await self.ws.send_text(json.dumps(message, ensure_ascii=False, default=str))

    async def error(self, msg_id: Any, code: str, message: str) -> None:
        await self.send({"type": "error", "id": msg_id, "error": {"code": code, "message": message}})

    def spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def context_tokens(self) -> int | None:
        if self.session.context is None or self.engine.state != "ready":
            return None
        try:
            return await self.engine.count_tokens(self.session.context)
        except ClefError:
            return None

    async def ack(self, msg_id: Any, event: str, **extra: Any) -> None:
        await self.send({"type": "ack", "id": msg_id, "event": event, **extra})

    # -- handlers -----------------------------------------------------------

    async def handle(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        msg_id = msg.get("id")
        s = self.session

        if kind == "ping":
            await self.send({"type": "pong", "id": msg_id, "ts": msg.get("ts"), "server_ts": time.time()})
        elif kind == "session.get":
            await self.send({"type": "session", "id": msg_id, **s.describe()})
        elif kind == "session.configure":
            s.settings = validate_settings(msg.get("settings"), s.settings)
            await self.ack(msg_id, kind, settings=s.settings.model_dump())
        elif kind == "context.set":
            if "context" not in msg:
                raise InputError("context.set requires 'context'")
            s.context = msg["context"]
            await self.ack(msg_id, kind, context_tokens=await self.context_tokens())
        elif kind == "context.append":
            if "context" not in msg:
                raise InputError("context.append requires 'context'")
            s.context = _append(s.context, msg["context"], str(msg.get("separator", "\n")))
            await self.ack(msg_id, kind, context_tokens=await self.context_tokens())
        elif kind == "context.clear":
            s.context = None
            await self.ack(msg_id, kind, context_tokens=None)
        elif kind == "questions.set":
            s.questions = validate_questions(msg.get("questions"))
            await self.ack(msg_id, kind, question_ids=list(s.questions))
        elif kind == "questions.add":
            s.questions = {**s.questions, **validate_questions(msg.get("questions"))}
            await self.ack(msg_id, kind, question_ids=list(s.questions))
        elif kind == "questions.remove":
            ids = msg.get("ids") or []
            if not isinstance(ids, list):
                raise InputError("questions.remove requires 'ids' as a list")
            for qid in ids:
                s.questions.pop(str(qid), None)
            await self.ack(msg_id, kind, question_ids=list(s.questions))
        elif kind == "decide":
            await self.inflight.acquire()
            self.spawn(self.decide(msg))
        else:
            raise InputError(f"unknown event type: {kind!r}")

    async def decide(self, msg: dict[str, Any]) -> None:
        msg_id = msg.get("id")
        received = time.perf_counter()
        try:
            s = self.session
            context = msg["context"] if "context" in msg else s.context
            if context is None:
                raise InputError("no context: send context.set first or include 'context'")
            questions = validate_questions(msg["questions"]) if "questions" in msg else s.questions
            if not questions:
                raise InputError("no questions: send questions.set first or include 'questions'")
            decide_settings = validate_settings(msg.get("settings"), s.settings)
            result = await run_decision(
                self.engine,
                self.settings,
                context,
                questions,
                decide_settings,
                images=msg.get("images") or None,
                videos=msg.get("videos") or None,
            )
            result["timing"]["server_ms"] = round((time.perf_counter() - received) * 1000, 2)
            await self.send({"type": "decision", "id": msg_id, **result})
        except ClefError as exc:
            await self.error(msg_id, exc.code, exc.message)
        except Exception as exc:  # noqa: BLE001
            log.exception("decide failed")
            await self.error(msg_id, "internal_error", str(exc))
        finally:
            self.inflight.release()

    async def announce_when_ready(self) -> None:
        await self.engine.ready_event.wait()
        await self.send({"type": "status", "state": self.engine.state, "error": self.engine.error})

    async def run(self) -> None:
        engine = self.engine
        await self.send(
            {
                "type": "ready",
                "session_id": self.session.id,
                "server_version": __version__,
                "model": engine.model_name,
                "state": engine.state,
                "limits": {
                    "max_length": self.settings.max_length,
                    "max_inflight": self.settings.ws_max_inflight,
                },
            }
        )
        if engine.state != "ready":
            self.spawn(self.announce_when_ready())

        while True:
            raw = await self.ws.receive_text()
            try:
                msg = json.loads(raw)
                if not isinstance(msg, dict):
                    raise ValueError
            except ValueError:
                await self.error(None, "invalid_json", "messages must be JSON objects")
                continue
            try:
                await self.handle(msg)
            except ClefError as exc:
                await self.error(msg.get("id"), exc.code, exc.message)


@router.websocket("/v1/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    if not websocket_authorized(websocket):
        await websocket.close(code=4401, reason="missing or invalid API key")
        return
    await websocket.accept()
    connection = Connection(websocket)
    try:
        await connection.run()
    except WebSocketDisconnect:
        pass
    finally:
        for task in list(connection.tasks):
            task.cancel()
