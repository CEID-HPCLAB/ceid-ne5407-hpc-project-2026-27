"""Search space and seeded sampling. COMPLETE: you may use this module as it is.

Every configuration is drawn from its own random generator, seeded with
(search_seed, config_id). The same configuration is therefore produced no
matter which process samples it, when, or in which order. Do not sample
configurations from a shared, global generator.
"""

import math

import numpy as np

SPACE = {
    "lr":           ("loguniform", 1e-4, 3e-2),
    "weight_decay": ("loguniform", 1e-7, 1e-2),
    "blocks":       ("int", 1, 4),                 # inclusive
    "width":        ("choice", (64, 128, 256)),
    "norm":         ("choice", ("layer", "batch")),
    "batch_size":   ("choice", (512, 1024, 2048)),
    "dropout":      ("uniform", 0.0, 0.3),
    "warmup_frac":  ("uniform", 0.0, 0.1),
    "clip_norm":    ("choice", (0.5, 1.0, 5.0)),
}


def _draw(rng, spec):
    kind = spec[0]
    if kind == "loguniform":
        lo, hi = spec[1], spec[2]
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    if kind == "uniform":
        return float(rng.uniform(spec[1], spec[2]))
    if kind == "int":
        return int(rng.integers(spec[1], spec[2] + 1))
    if kind == "choice":
        values = spec[1]
        v = values[int(rng.integers(len(values)))]
        return v if isinstance(v, str) else type(v)(v)
    raise ValueError(f"unknown distribution {kind!r}")


def sample_config(search_seed: int, config_id: int) -> dict:
    """Return configuration `config_id` of the search with seed `search_seed`.

    Keys are sampled in the fixed order of SPACE, so adding a key at the end
    does not change the values of the existing keys.
    """
    rng = np.random.default_rng([search_seed, config_id])
    return {key: _draw(rng, spec) for key, spec in SPACE.items()}


if __name__ == "__main__":
    for i in range(3):
        print(i, sample_config(0, i))
