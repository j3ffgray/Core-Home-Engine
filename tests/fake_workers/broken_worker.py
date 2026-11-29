"""A worker that dies before it listens, like one whose environment is missing a package."""

import sys

print("loading the model", flush=True)
print("ModuleNotFoundError: No module named 'torch'", flush=True)
sys.exit(2)
