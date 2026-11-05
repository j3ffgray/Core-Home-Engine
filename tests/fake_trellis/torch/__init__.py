"""Fake torch: just the CUDA bookkeeping the mesh worker calls."""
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
    peak = 0

    def is_available(self):
        return True

    def set_device(self, d):
        pass

    def set_per_process_memory_fraction(self, f, i):
        self.fraction = f

    def mem_get_info(self, d=None):
        import os
        free = float(os.environ.get("FAKE_TORCH_FREE_GB", "20")) * 1e9
        return int(free), int(24e9)

    def get_device_name(self, d=None):
        return "Fake RTX"

    def memory_reserved(self, d=None):
        return int(1.5e9)

    def memory_allocated(self, d=None):
        return int(1e9)

    def max_memory_allocated(self, d=None):
        return int(7.5e9)

    def reset_peak_memory_stats(self, d=None):
        pass

    def empty_cache(self):
        self.emptied = getattr(self, "emptied", 0) + 1

    def synchronize(self, d=None):
        pass


cuda = _Cuda()
