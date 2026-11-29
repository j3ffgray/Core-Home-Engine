"""CORE: a LAN service host for Clef-Flash decisions, Amaran lights and a multimodal content store."""

__version__ = "0.2.0"

# Downloads, caches and compiled kernels go to <project>/.cache, not the user profile (see localenv.py).
# This runs on the first import, before torch loads, so every entry point and worker is covered.
from . import localenv as _localenv

_localenv.apply("runtime")
