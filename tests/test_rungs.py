"""Tests for hpo/rungs.py. Run with: python -m pytest tests/"""

import math

import pytest

from hpo.rungs import budget, num_rungs, rung_resources, rung_sizes

N = 10_000_000


def test_base_setting_matches_the_table():
    res = rung_resources(N, N / 81, 3)
    assert res == [123_457, 370_370, 1_111_111, 3_333_333, 10_000_000]
    assert num_rungs(N, N / 81, 3) == 5


def test_top_rung_is_exactly_R():
    for R, eta, k in [(200_000, 3, 4), (1_000_000, 2, 6), (N, 4, 3), (N, 3, 2)]:
        res = rung_resources(R, R / eta**k, eta)
        assert res[-1] == R
        assert len(res) == k + 1


def test_floating_point_logarithm_is_not_trusted():
    # math.log(243, 3) == 4.999999999999999, so int(...) would give 4
    assert math.log(243, 3) < 5
    assert num_rungs(243, 1, 3) == 6
    assert rung_resources(243, 1, 3) == [1, 3, 9, 27, 81, 243]
    assert num_rungs(2**20, 1, 2) == 21


@pytest.mark.parametrize("eta", [2, 3, 4, 5])
@pytest.mark.parametrize("k", range(0, 8))
def test_many_ratios(eta, k):
    R = 7 * eta**k
    assert num_rungs(R, 7, eta) == k + 1
    assert rung_resources(R, 7, eta) == [7 * eta**j for j in range(k + 1)]


def test_ratio_that_is_not_a_power_raises():
    with pytest.raises(ValueError):
        num_rungs(100, 1, 3)
    with pytest.raises(ValueError):
        rung_resources(N, N / 80, 3)


def test_sha_sizes_and_budget():
    sizes = rung_sizes(81, 3, 5)
    assert sizes == [81, 27, 9, 3, 1]
    res = rung_resources(N, N / 81, 3)
    assert budget(sizes, res, N) == pytest.approx(5.0, rel = 1e-6)
    assert rung_sizes(100, 3, 5) == [100, 33, 11, 3, 1]


def test_speedup_limit_of_the_base_setting():
    res = rung_resources(N, N / 81, 3)
    B = budget(rung_sizes(81, 3, 5), res, N)
    assert B / sum(r / N for r in res) == pytest.approx(3.35, abs = 0.01)
