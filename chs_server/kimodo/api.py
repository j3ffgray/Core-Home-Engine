"""Kimodo jobs over the shared job API (``chs_server.jobs``).

``POST /v1/kimodo/jobs`` with JSON::

    {"prompts": "A person walks forward, then sits down.",       // or a timeline:
     "prompts": [{"text": "A person walks forward.", "duration": 3},
                 {"text": "The person sits down.", "duration": 2}],
     "duration_s": 5,                 // total, for prompts without a duration (default 5 s each)
     "num_samples": 1,                // 1-4: motion.npz, motion_1.npz, ...
     "seed": 42,                      // the same seed gives the same motion
     "constraints": [...],            // Kimodo constraint sets, as in its constraints.json
     "extract_keys": "auto",          // or [1.5, 4.0] (seconds) or null: keys.json (core-posekeys)
     "bvh": false}                    // also motion.bvh

returns ``202`` with the job; ``GET /v1/kimodo/jobs/{id}`` shows its stage (encode, sample, export) and
progress, and when it is done ``urls``/``uris`` list the files. ``POST /v1/kimodo/generate`` answers with
``motion.npz`` itself. ``GET /v1/kimodo/schema`` describes the request.
"""

from __future__ import annotations

from typing import Any

from ..jobs import job_router


def get_engine(conn: Any):
    return getattr(conn.app.state, "kimodo", None)


routers = [job_router("kimodo", get_engine)]
