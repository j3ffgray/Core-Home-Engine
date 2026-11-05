"""Fake o_voxel.postprocess.to_glb: records its arguments and writes a real (tiny) GLB on export."""
import json
import os
import sys

CALLS = []


class _Glb:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.vertices = list(range(642))
        self.faces = list(range(1280))

    def export(self, path, extension_webp=True):
        sys.path.insert(0, os.environ["FAKE_WORKER_DIR"])
        from worker import mock_glb  # the real worker's GLB writer

        mock_glb(__import__("pathlib").Path(path), (0.2, 0.4, 0.8))
        with open(str(path) + ".args.json", "w") as f:
            json.dump({**{k: v for k, v in self.kwargs.items() if isinstance(v, (int, float, bool, str))},
                       "extension_webp": extension_webp}, f)


def to_glb(**kwargs):
    for name in ("vertices", "faces", "attr_volume", "coords", "attr_layout", "voxel_size", "aabb"):
        assert name in kwargs, name
    return _Glb(kwargs)
