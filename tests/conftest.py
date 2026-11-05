"""Test-wide settings: keep service switches and the content store in a throwaway folder."""

from __future__ import annotations

import os
import tempfile

_DATA = tempfile.mkdtemp(prefix="clefserver-test-")
os.environ["CLEF_DATA_DIR"] = _DATA
os.environ.setdefault("CLEF_MOCK", "true")
