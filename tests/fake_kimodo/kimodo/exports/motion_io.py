import numpy as np


def save_kimodo_npz(path, output):
    with open(path, "wb") as f:
        np.savez(f, **output)
