"""One lock for loading Hugging Face models in this process.

``transformers`` resolves most of its names lazily, on first use, and that isn't thread-safe.
When the Clef engine and the content store's embedder load at the same time on their own threads
(both start with the server), one of them can fail with
``ImportError: cannot import name 'BitsAndBytesConfig' from 'transformers'``.
Every model load holds this lock, so the loads run one after the other.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Iterator

LOAD_LOCK = threading.RLock()


@contextmanager
def model_loading(what: str, log: logging.Logger) -> Iterator[None]:
    if not LOAD_LOCK.acquire(blocking=False):
        log.info("%s: waiting for another model to finish loading", what)
        LOAD_LOCK.acquire()
    try:
        yield
    finally:
        LOAD_LOCK.release()
