"""Retarget over REST and WebSocket: the standard job API (``chs_server.jobs``) plus a live session.

``POST /v1/retarget/jobs`` with ``{"glb": "core://rig/jobs/<id>/rigged.glb", "bonemap": "core://bonemap/jobs/<id>/bonemap.json",
"motion": "core://kimodo/jobs/<id>/motion.npz", "clip_name": "Walk", "fps": 30}`` (or ``/jobs/form`` with the three files
uploaded) queues a job; it ends with ``animated.glb`` and ``report.json``. ``WS /v1/retarget/ws`` also takes
``{"op": "open", "glb": ..., "bonemap": ...}`` for a live session (see ``live.py``).
"""

from __future__ import annotations

from ..jobs import job_router
from .live import RetargetLiveSession


def _engine(conn):
    return getattr(conn.app.state, "retarget", None)


routers = [job_router("retarget", _engine, live=RetargetLiveSession)]
