"""Fake torch: just what the Kimodo worker's adapter calls."""
import contextlib

__version__ = "0.0-fake"


class _Version:
    cuda = "12.8"


version = _Version()


class device:  # noqa: N801
    def __init__(self, spec="cuda:0"):
        self.type, _, idx = str(spec).partition(":")
        self.index = int(idx) if idx else 0

    def __str__(self):
        return f"{self.type}:{self.index}"


class _Cuda:
    def is_available(self):
        return True

    def set_device(self, d):
        pass

    def get_device_name(self, d=None):
        return "Fake RTX"

    def mem_get_info(self, d=None):
        return int(20e9), int(24e9)

    def memory_reserved(self, d=None):
        return int(3e9)

    def memory_allocated(self, d=None):
        return int(2e9)

    def max_memory_allocated(self, d=None):
        return int(2.5e9)

    def empty_cache(self):
        pass


cuda = _Cuda()


@contextlib.contextmanager
def inference_mode():
    yield
