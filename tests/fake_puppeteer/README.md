A stand-in for [Puppeteer](https://github.com/Seed3D/Puppeteer), used by `tests/test_rig.py`.

`skeleton/demo.py` and `skinning/main.py` take the same flags as Puppeteer's and write the same
files (`<save_name>/model_pred.txt`, `model_skin.npy`), without a GPU or model weights.
`torch/distributed/run.py` stands in for `python -m torch.distributed.run`. The tests copy this
folder somewhere temporary, add empty checkpoint files, and point `CHS_RIG_PUPPETEER_DIR` at it
with `CHS_RIG_RUNNER=native`, so CORE's real runner code path is what gets tested.
