"""Stand-in for Puppeteer's skeleton/demo.py: same flags, same output file, no GPU.

Reads the OBJ, writes ``<output_dir>/<save_name>/<mesh>_pred.txt`` with a small skeleton: a root at
the centre and two-joint chains out to the top, bottom and sides. FAKE_PUPPETEER_FAIL=skeleton makes
it fail; FAKE_PUPPETEER_SLEEP=<seconds> makes it slow (for cancel tests).
"""

import argparse
import os
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--input_path", required=True)
p.add_argument("--output_dir", required=True)
p.add_argument("--save_name", required=True)
p.add_argument("--pretrained_weights", required=True)
p.add_argument("--input_pc_num", type=int)
p.add_argument("--seed", type=int)
p.add_argument("--num_beams", type=int)
for flag in ("--apply_marching_cubes", "--joint_token", "--seq_shuffle", "--hier_order"):
    p.add_argument(flag, action="store_true")
a = p.parse_args()

print("fake Puppeteer skeleton:", " ".join(sys.argv[1:]), flush=True)
if not Path(a.pretrained_weights).exists():
    sys.exit(f"checkpoint {a.pretrained_weights} not found")
if not (a.joint_token and a.seq_shuffle and a.apply_marching_cubes and a.num_beams == 1):
    sys.exit("expected the recommended approach: joint tokens, seq_shuffle, marching cubes, 1 beam")
time.sleep(float(os.environ.get("FAKE_PUPPETEER_SLEEP", "0")))
if os.environ.get("FAKE_PUPPETEER_FAIL") == "skeleton":
    print("RuntimeError: CUDA out of memory (fake)", flush=True)
    sys.exit(1)

V = [tuple(map(float, line.split()[1:4])) for line in open(a.input_path) if line.startswith("v ")]
lo = [min(v[i] for v in V) for i in range(3)]
hi = [max(v[i] for v in V) for i in range(3)]
c = [(lo[i] + hi[i]) / 2 for i in range(3)]
joints = [("root", c)]
hier = []
for name, axis, end in (("up", 1, hi[1]), ("down", 1, lo[1]), ("left", 0, hi[0]), ("right", 0, lo[0])):
    prev = "root"
    for k in (1, 2):
        q = list(c)
        q[axis] = c[axis] + (end - c[axis]) * 0.45 * k
        joints.append((f"{name}{k}", q))
        hier.append((prev, f"{name}{k}"))
        prev = f"{name}{k}"
out = Path(a.output_dir) / a.save_name
out.mkdir(parents=True, exist_ok=True)
stem = Path(a.input_path).stem
with open(out / f"{stem}_pred.txt", "w") as f:
    for n, q in joints:
        f.write(f"joints {n} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}\n")
    f.write("root root\n")
    for x, y in hier:
        f.write(f"hier {x} {y}\n")
print(f"wrote {len(joints)} joints", flush=True)
