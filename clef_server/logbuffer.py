"""Keeps the most recent log lines in memory so each service tab in the UI can show its own log."""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections import deque
from typing import Any

_FORMAT = logging.Formatter("%(message)s")


class LogBuffer(logging.Handler):
    def __init__(self, capacity: int = 2000) -> None:
        super().__init__(level=logging.DEBUG)
        self.lines: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._seq = itertools.count(1)
        self._lock_ = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = _FORMAT.format(record)
            if record.exc_info:
                message += "\n" + _FORMAT.formatException(record.exc_info)
            with self._lock_:
                self.lines.append({
                    "seq": next(self._seq),
                    "t": record.created,
                    "level": record.levelname,
                    "logger": record.name,
                    "message": message,
                })
        except Exception:  # noqa: BLE001 - logging must never raise
            self.handleError(record)

    def tail(self, prefixes: tuple[str, ...] | None = None, limit: int = 200, after: int = 0,
             min_level: int = logging.DEBUG) -> list[dict[str, Any]]:
        with self._lock_:
            lines = list(self.lines)
        out = [
            line for line in lines
            if line["seq"] > after
            and logging.getLevelName(line["level"]) >= min_level
            and (not prefixes or line["logger"].startswith(prefixes))
        ]
        return out[-limit:]

    def counts_since(self, prefixes: tuple[str, ...], seconds: float) -> dict[str, int]:
        cutoff = time.time() - seconds
        counts = {"WARNING": 0, "ERROR": 0}
        with self._lock_:
            for line in self.lines:
                if line["t"] >= cutoff and line["logger"].startswith(prefixes) and line["level"] in counts:
                    counts[line["level"]] += 1
        return counts


_buffer: LogBuffer | None = None


def install(capacity: int = 2000, level: str = "info") -> LogBuffer:
    """Attach the buffer once (idempotent) to our loggers and uvicorn's."""
    global _buffer
    if _buffer is None:
        _buffer = LogBuffer(capacity)
        for name in ("clef_server", "uvicorn.error"):
            logger = logging.getLogger(name)
            logger.addHandler(_buffer)
            if logger.level == logging.NOTSET:
                logger.setLevel(level.upper())
    return _buffer


def get() -> LogBuffer:
    return _buffer or install()
