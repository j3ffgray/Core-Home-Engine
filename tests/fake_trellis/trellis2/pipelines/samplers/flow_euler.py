"""Like the real module: a module-level ``tqdm`` that the sampler loop calls by name."""

def tqdm(iterable, desc="", disable=False):  # replaced by the worker's progress hook
    return iterable


def sample(desc, steps):
    for _ in tqdm(list(range(steps)), desc=desc, disable=False):
        pass
