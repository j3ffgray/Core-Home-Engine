"""Fake trellis2 Mesh: fill_holes can fail once like CuMesh does when PyTorch's cache holds the memory."""
import os

CALLS = {"fill_holes": 0}


class Mesh:
    def fill_holes(self, max_hole_perimeter=3e-2):
        CALLS["fill_holes"] += 1
        if os.environ.get("FAKE_FILL_OOM_ONCE") and CALLS["fill_holes"] == 1:
            raise RuntimeError("[CuMesh] CUDA error:\n    Error code: 2\n    Error text: out of memory")
        self.filled = True

    def simplify(self, target=1000000, verbose=False, options={}):
        self.simplified = target
