"""Tests for hpo/space.py. Run with: python -m pytest tests/"""

import math

from hpo.space import SPACE, sample_config


def test_same_seed_same_configuration():
    assert sample_config(0, 17) == sample_config(0, 17)


def test_independent_of_sampling_order():
    forward = [sample_config(1, i) for i in range(50)]
    backward = [sample_config(1, i) for i in reversed(range(50))][::-1]
    assert forward == backward


def test_different_ids_and_seeds_differ():
    assert sample_config(0, 0) != sample_config(0, 1)
    assert sample_config(0, 0) != sample_config(1, 0)


def test_values_are_inside_the_space():
    for i in range(2000):
        c = sample_config(3, i)
        assert set(c) == set(SPACE)
        assert 1e-4 <= c["lr"] <= 3e-2
        assert 1e-7 <= c["weight_decay"] <= 1e-2
        assert c["blocks"] in (1, 2, 3, 4)
        assert c["width"] in (64, 128, 256)
        assert c["norm"] in ("layer", "batch")
        assert c["batch_size"] in (512, 1024, 2048)
        assert 0.0 <= c["dropout"] <= 0.3
        assert 0.0 <= c["warmup_frac"] <= 0.1
        assert c["clip_norm"] in (0.5, 1.0, 5.0)


def test_log_uniform_is_log_uniform():
    lrs = [math.log10(sample_config(4, i)["lr"]) for i in range(20000)]
    mid = (math.log10(1e-4) + math.log10(3e-2)) / 2
    below = sum(v < mid for v in lrs) / len(lrs)
    assert abs(below - 0.5) < 0.02
