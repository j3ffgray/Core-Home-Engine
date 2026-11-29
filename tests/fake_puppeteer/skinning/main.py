"""Stand-in for Puppeteer's skinning/main.py: same flags, writes ``<save_folder>/<mesh>_skin.npy`` [V, J].

Each vertex goes fully to its nearest joint. FAKE_PUPPETEER_FAIL=skinning makes it fail;
FAKE_PUPPETEER_SKIN=mismatch writes weights for the wrong number of vertices.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
for name in ("--num_workers", "--batch_size", "--pretrained_weights", "--input_skel_folder", "--mesh_folder", "--depth",
             "--save_folder"):
    p.add_argument(name, required=True)
for flag in ("--generate", "--save_skin_npy", "--post_filter"):
    p.add_argument(flag, action="store_true")
a = p.parse_args()
print("fake Puppeteer skinning:", " ".join(sys.argv[1:]), flush=True)
if os.environ.get("FAKE_PUPPETEER_FAIL") == "skinning":
    print("Traceback (most recent call last):\nRuntimeError: fake skinning failure", flush=True)
    sys.exit(2)
for skel in sorted(Path(a.input_skel_folder).glob("*.txt")):
    names, pos = [], []
    for line in open(skel):
        t = line.split()
        if t and t[0] == "joints":
            names.append(t[1])
            pos.append([float(x) for x in t[2:5]])
    V = np.array([[float(x) for x in line.split()[1:4]] for line in open(Path(a.mesh_folder) / f"{skel.stem}.obj")
                  if line.startswith("v ")])
    if os.environ.get("FAKE_PUPPETEER_SKIN") == "mismatch":
        V = V[:-1]
    d = np.linalg.norm(V[:, None, :] - np.array(pos)[None], axis=-1)
    W = np.zeros_like(d, dtype=np.float32)
    W[np.arange(len(V)), d.argmin(1)] = 1
    Path(a.save_folder).mkdir(parents=True, exist_ok=True)
    np.save(Path(a.save_folder) / f"{skel.stem}_skin.npy", W)
    print(f"skinned {len(V)} vertices to {len(names)} joints", flush=True)
