SEED = [None, None]


def seed_everything(seed, deterministic=False):
    SEED[0], SEED[1] = int(seed), bool(deterministic)
