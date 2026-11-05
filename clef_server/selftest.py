"""GPU self-test and benchmark for the tracking and image services.

    .venv\\Scripts\\python -m clef_server.selftest track     (or: selftest.cmd track)
    .venv\\Scripts\\python -m clef_server.selftest image
    .venv\\Scripts\\python -m clef_server.selftest all

Runs against the real models with your .env settings (downloads them if needed). Stop the CORE
server first, or switch the services off, so the numbers aren't shared with live traffic.

track: tracks points on a synthetic video whose motion is known exactly, checks that stepping
       several sessions in one batch gives the same answer as stepping them one by one, checks
       that a point added on a later frame is tracked from there, then measures frames per
       second at batch 1/4/8 and the GPU memory for weights and per-session state.
image: draws 512x512 frames with klein 4B and reports the time per stage and GPU memory.
       Saves an example to data/selftest_image.jpg.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

from .config import get_settings
from .gpu import gb, tensor_bytes


def _texture(size: int, seed: int) -> np.ndarray:
    """A smooth random colour texture: easy to track, no repeating pattern."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    small = (rng.random((size // 16, size // 16, 3)) * 255).astype(np.uint8)
    big = Image.fromarray(small).resize((size, size), Image.BICUBIC)
    fine = (rng.random((size // 4, size // 4, 3)) * 255).astype(np.uint8)
    detail = Image.fromarray(fine).resize((size, size), Image.BICUBIC)
    return np.asarray(Image.blend(big, detail, 0.35))


def _video(seed: int, frames: int, crop: int, dx: float, dy: float) -> list[np.ndarray]:
    """Frames of a camera panning over a texture by (dx, dy) pixels per frame: content moves by (-dx, -dy)."""
    tex = _texture(crop * 2, seed)
    ox, oy = crop // 4, crop // 2
    return [tex[int(oy + t * dy): int(oy + t * dy) + crop, int(ox + t * dx): int(ox + t * dx) + crop] for t in range(frames)]


def _model_frames(frames: list[np.ndarray], size: int) -> list[np.ndarray]:
    from PIL import Image

    return [np.asarray(Image.fromarray(f).resize((size, size), Image.BILINEAR)) for f in frames]


def run_track() -> bool:
    from .track.engine import COORD, FAR, TrackEngine

    settings = get_settings()
    engine = TrackEngine(settings)
    print(f"\n== Point tracking: {settings.track_model} on {settings.track_device} ({settings.track_dtype}) ==")
    t = time.perf_counter()
    engine._load()
    print(f"loaded in {time.perf_counter() - t:.1f}s · weights {engine.weights_bytes / 1e9:.2f} GB · {engine.checkpoint}")
    torch = engine.torch
    S = engine.input_size
    crop, n_frames, dx, dy = 512, 24, 3.0, -2.0
    ok = True

    def make_queries(points_xy: np.ndarray, start: np.ndarray, capacity: int) -> np.ndarray:
        q = np.zeros((capacity, 3), dtype=np.float32)
        q[:, 0] = FAR
        q[: len(points_xy), 0] = start
        q[: len(points_xy), 1] = points_xy[:, 1] * COORD / crop
        q[: len(points_xy), 2] = points_xy[:, 0] * COORD / crop
        return q

    def run(videos: list[list[np.ndarray]], queries: list[np.ndarray], batched: bool) -> list[np.ndarray]:
        """Track; returns per video an array [T, Q, 2] of (x, y) in crop pixels."""
        out = [[] for _ in videos]
        groups = [list(range(len(videos)))] if batched else [[i] for i in range(len(videos))]
        for group in groups:
            states = [None] * len(group)
            for step in range(len(videos[0])):
                video = np.stack([videos[i][step] for i in group])
                q = np.stack([queries[i] for i in group]).copy()
                q[..., 0] -= step
                tracks, _, states = engine._forward(video, q, states)
                for j, i in enumerate(group):
                    out[i].append(tracks[j][:, ::-1] * crop / COORD)
        return [np.stack(o) for o in out]

    rng = np.random.default_rng(0)
    pts = rng.uniform(160, 352, size=(12, 2)).astype(np.float32)  # (x, y) in the 512px crop, away from the edges

    # 1. accuracy on known motion -------------------------------------------------------------
    video = _model_frames(_video(1, n_frames, crop, dx, dy), S)
    q = make_queries(pts, np.zeros(len(pts)), 16)
    tracks = run([video], [q], batched=True)[0][:, : len(pts)]
    truth = np.stack([pts - np.array([dx, dy]) * t for t in range(n_frames)])
    err = np.linalg.norm(tracks - truth, axis=-1)
    good = float(np.median(err[-1])) < 6.0
    ok &= good
    print(f"[{'ok' if good else 'FAIL'}] known motion: median error {np.median(err):.2f}px, at the last frame "
          f"{np.median(err[-1]):.2f}px (of 512; the scene moved {abs(dx) * n_frames:.0f}, {abs(dy) * n_frames:.0f}px)")
    swapped = np.linalg.norm(tracks[..., ::-1] - truth, axis=-1)
    if np.median(swapped[-1]) < np.median(err[-1]) / 2:
        print("       !! x and y look swapped: the coordinate order needs fixing")
        ok = False

    # 2. batched == one at a time -------------------------------------------------------------
    videos = [_model_frames(_video(seed, 8, crop, dx * (seed % 3 - 1), dy * (seed % 2)), S) for seed in (2, 3, 4)]
    queries = [make_queries(pts[: 4 + 2 * i], np.zeros(4 + 2 * i), 16) for i in range(3)]
    alone = run(videos, queries, batched=False)
    together = run(videos, queries, batched=True)
    diff = max(float(np.abs(a - b).max()) for a, b in zip(alone, together))
    good = diff < 1.0
    ok &= good
    print(f"[{'ok' if good else 'FAIL'}] batching: largest difference between batched and single sessions {diff:.3f}px")

    # 3. a point added on a later frame ---------------------------------------------------------
    late_at = 8
    start = np.zeros(len(pts))
    start[-3:] = late_at  # the last three points are queried at frame 8, where they really are then
    late_pts = pts.copy()
    late_pts[-3:] = pts[-3:] - np.array([dx, dy]) * late_at
    q = make_queries(late_pts, start, 16)
    tracks = run([video], [q], batched=True)[0][:, : len(pts)]
    late_err = np.linalg.norm(tracks[late_at:, -3:] - truth[late_at:, -3:], axis=-1)
    good = float(np.median(late_err)) < 6.0
    ok &= good
    print(f"[{'ok' if good else 'FAIL'}] late points: median error {np.median(late_err):.2f}px for points added at frame {late_at}")

    # 4. speed and memory ---------------------------------------------------------------------
    print("\nspeed (64 point slots per session):")
    dev = engine.device
    frame = video[0]
    for b in (1, 4, 8):
        states = [None] * b
        q = np.stack([make_queries(pts, np.zeros(len(pts)), 64)] * b)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        base = torch.cuda.memory_allocated(dev) if dev.type == "cuda" else 0
        n = 60
        for i in range(n + 10):
            if i == 10:
                t = time.perf_counter()
            qq = q.copy()
            qq[..., 0] -= i
            _, _, states = engine._forward(np.stack([frame] * b), qq, states)
        dt = (time.perf_counter() - t) / n
        state_mb = tensor_bytes(states[0]) / 1e6
        peak = (torch.cuda.max_memory_allocated(dev) - base) / 1e9 if dev.type == "cuda" else 0
        print(f"  batch {b}: {dt * 1000:6.2f} ms per step = {b / dt:6.1f} frames/s in total, {1 / dt:6.1f} per stream"
              f" · state {state_mb:.0f} MB/session · working memory above weights {peak:.2f} GB")
        del states
    if dev.type == "cuda":
        print(f"\nGPU: {torch.cuda.get_device_name(dev)} · this process holds {gb(torch.cuda.memory_reserved(dev))} GB")
    engine._unload()
    return ok


def run_image() -> bool:
    from .imagegen.engine import ImageEngine, Job, default_params

    settings = get_settings()
    engine = ImageEngine(settings)
    print(f"\n== Image generation: {settings.image_model} · text encoder {settings.image_text_encoder} · "
          f"weights {settings.image_weights} ==")
    t = time.perf_counter()
    engine._load()
    torch = engine.torch
    dev = engine.device
    print(f"loaded in {time.perf_counter() - t:.1f}s · " + ", ".join(f"{k} {v / 1e9:.2f} GB" for k, v in engine.sizes.items()))
    params = default_params(settings)
    params.prompt = "a red fox standing in fresh snow at dawn, detailed fur, soft light"
    job = Job(params=params, refs=[], seed_a=42, seed_b=43, phase=0.0, version=0)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t = time.perf_counter()
    image, timing = engine._render(job)
    print(f"first image (includes prompt encoding, kernel warm-up): {(time.perf_counter() - t) * 1000:.0f} ms {timing}")
    out = Path(settings.data_dir) / "selftest_image.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out, quality=90)
    print(f"saved {out}")
    for label, refs in (("text only", []), ("with a 512px reference image", [image])):
        times = []
        for i in range(8):
            job = Job(params=params, refs=refs, seed_a=100 + i, seed_b=101 + i, phase=0.0, version=0)
            t = time.perf_counter()
            _, timing = engine._render(job)
            times.append(((time.perf_counter() - t) * 1000, timing))
        total = sorted(x[0] for x in times)[len(times) // 2]
        med = {k: sorted(x[1][k] for x in times)[len(times) // 2] for k in times[0][1]}
        print(f"{label}: {total:.0f} ms per {params.width}x{params.height} image = {1000 / total:.1f} images/s · "
              f"prompt {med['prompt_ms']:.0f} ms (cached), denoise {med['denoise_ms']:.0f} ms ({params.steps} steps), "
              f"VAE decode {med['decode_ms']:.0f} ms")
    if dev.type == "cuda":
        print(f"GPU memory: peak {gb(torch.cuda.max_memory_allocated(dev))} GB allocated, "
              f"{gb(torch.cuda.memory_reserved(dev))} GB reserved by this process")
    engine._unload()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["track", "image", "all"], nargs="?", default="all")
    args = parser.parse_args()
    settings = get_settings()
    os.environ.setdefault("HF_HOME", settings.hf_home)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if settings.mock:
        print("CLEF_MOCK is true in .env; the self-test needs the real models. Set it to false.")
        sys.exit(2)
    ok = True
    if args.what in ("track", "all"):
        ok &= run_track()
    if args.what in ("image", "all"):
        ok &= run_image()
    print("\nall checks passed" if ok else "\nSOME CHECKS FAILED (see above)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
