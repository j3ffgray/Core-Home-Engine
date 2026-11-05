"""Fake Trellis2ImageTo3DPipeline with the real method names and the real sampler descriptions."""
import json
import os
import time

from ..representations.mesh.base import Mesh
from .samplers import flow_euler


class _Mesh(Mesh):
    vertices = faces = attrs = coords = None
    voxel_size = 1 / 1024
    layout = {"base_color": slice(0, 3)}



class Trellis2ImageTo3DPipeline:
    low_vram = True

    @classmethod
    def from_pretrained(cls, path):
        p = cls()
        p.path = path
        return p

    def to(self, device):
        self.device = device

    def preprocess_image(self, image):
        return image.convert("RGB")

    def run(self, image, seed=42, preprocess_image=True, pipeline_type=None, sparse_structure_sampler_params=None,
            shape_slat_sampler_params=None, tex_slat_sampler_params=None, max_num_tokens=49152, **_):
        assert preprocess_image is False
        steps = (shape_slat_sampler_params or {}).get("steps", 3)
        log = os.environ.get("FAKE_PIPELINE_LOG")
        if log:
            with open(log, "w") as f:
                json.dump({"seed": seed, "pipeline_type": pipeline_type, "ss": sparse_structure_sampler_params,
                           "shape": shape_slat_sampler_params, "tex": tex_slat_sampler_params, "low_vram": self.low_vram}, f)
        delay = float(os.environ.get("FAKE_STEP_S", "0.02"))
        for desc, n in [("Sampling sparse structure", steps)] + [("Sampling shape SLat", steps)] * (2 if "cascade" in pipeline_type else 1) + [("Sampling texture SLat", steps)]:
            for _ in flow_euler.tqdm(list(range(n)), desc=desc, disable=False):
                time.sleep(delay)
        if os.environ.get("FAKE_RUN_CUDA_OOM"):
            raise RuntimeError("CUDA error: out of memory\nCUDA kernel errors might be asynchronously reported")
        mesh = _Mesh()
        mesh.fill_holes()  # as decode_latent does, after the texture stage
        return [mesh]
