"""``python -m clef_server`` — start the server (single worker: one model copy in VRAM)."""

from __future__ import annotations

import logging
import os

import uvicorn

from . import lifecycle
from .config import get_settings
from .services import lan_addresses


def main() -> None:
    settings = get_settings()
    os.environ.setdefault("HF_HOME", settings.hf_home)
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    log = logging.getLogger("clef_server")
    for address in lan_addresses() or ["localhost"]:
        log.info("Console: http://%s:%d/   API docs: http://%s:%d/docs", address, settings.port, address, settings.port)
    config = uvicorn.Config(
        "clef_server.main:app",
        host=settings.host,
        port=settings.port,
        workers=1,
        log_level=settings.log_level,
        ws_max_size=64 * 1024 * 1024,
        # On shutdown, give open WebSockets and streams this long to close before they are dropped.
        timeout_graceful_shutdown=10,
    )
    server = uvicorn.Server(config)
    lifecycle.server = server  # lets the console's Shut down button end the process cleanly
    server.run()
    log.info("CORE has shut down")


if __name__ == "__main__":
    main()
