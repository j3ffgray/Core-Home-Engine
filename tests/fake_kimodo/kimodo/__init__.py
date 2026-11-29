"""Fake NVIDIA kimodo: load_model and a model whose __call__ returns Kimodo-shaped SOMA77 output."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

__version__ = "0.0-fake"
DEFAULT_MODEL = "Kimodo-SOMA-RP-v1"
_MOCK = Path(__file__).resolve().parents[3] / "chs_server" / "kimodo" / "mock.py"


def _mock():
    spec = importlib.util.spec_from_file_location("fake_kimodo_mock", _MOCK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def log(event, **data):
    path = os.environ.get("FAKE_KIMODO_LOG")
    if not path:
        return
    entries = json.loads(Path(path).read_text()) if Path(path).exists() else []
    entries.append({"event": event, **data})
    Path(path).write_text(json.dumps(entries, default=str))


class _Skeleton:
    def __init__(self, mock, joints):
        names, parents, offsets = mock.skeleton77()
        if joints == 77:
            self.name = "somaskel77"
            self.bone_order_names_with_parents = [(n, None if p < 0 else names[p]) for n, p in zip(names, parents)]
            self.neutral_joints = mock._neutral(parents, offsets).astype(np.float32)
        else:
            self.name = "somaskel30"


class Kimodo:
    def __init__(self, text_encoder):
        self._m = _mock()
        self.text_encoder = text_encoder
        self.fps = 30.0
        self.skeleton = _Skeleton(self._m, 30)
        self.output_skeleton = _Skeleton(self._m, 77)

    def __call__(self, prompts, num_frames, num_denoising_steps, multi_prompt=False, constraint_lst=[], cfg_weight=[2.0, 2.0],
                 num_samples=None, cfg_type=None, return_numpy=False, first_heading_angle=None, num_transition_frames=5,
                 post_processing=False, root_margin=0.04, progress_bar=None):
        from . import tools
        from .model import kimodo_model

        texts = prompts if isinstance(prompts, list) else [prompts]
        frames = num_frames if isinstance(num_frames, list) else [num_frames]
        log("call", texts=texts, frames=frames, multi_prompt=multi_prompt, num_samples=num_samples,
            constraints=len(constraint_lst), steps=num_denoising_steps, post_processing=post_processing,
            return_numpy=return_numpy, seed=tools.SEED[0], deterministic=tools.SEED[1],
            encoder_device=getattr(self.text_encoder, "device", None))
        bar = kimodo_model.tqdm if multi_prompt else progress_bar  # as the real multi-prompt path does
        for _ in bar(range(4)):
            pass
        n = num_samples or 1
        outs = [self._m.generate([{"text": t, "duration": f / 30} for t, f in zip(texts, frames)], tools.SEED[0] + i)
                for i in range(n)]
        keys = ("local_rot_mats", "global_rot_mats", "posed_joints", "root_positions", "smooth_root_pos",
                "global_root_heading")
        out = {k: np.stack([o[k] for o in outs]) for k in keys}
        T = out["posed_joints"].shape[1]
        out["foot_contacts"] = np.zeros((n, T, 6), dtype=bool)  # 77-joint output: six channels
        if num_samples is None:
            out = {k: v[0] for k, v in out.items()}
        return out


def load_model(modelname=None, device=None, eval_mode=True, default_family="Kimodo", return_resolved_name=False,
               text_encoder=None, text_encoder_fp32=False):
    log("load_model", modelname=modelname, device=device, default_family=default_family,
        text_encoder=type(text_encoder).__name__ if text_encoder is not None else None,
        env_mode=os.environ.get("TEXT_ENCODER_MODE"), env_device=os.environ.get("TEXT_ENCODER_DEVICE"))
    model = Kimodo(text_encoder)
    return (model, modelname) if return_resolved_name else model
