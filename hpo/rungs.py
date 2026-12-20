"""Rung computation. SKELETON: you write the bodies.

The tests in tests/test_rungs.py define the expected behaviour. Run them with

    python -m pytest tests/test_rungs.py

Requirements (README, Section 11.3):
  * rungs are computed from (R, r_min, eta), never typed in;
  * they work for any ratio R / r_min that is a power of eta, including
    cases where a floating-point logarithm is off by one;
  * the top rung is exactly R;
  * when r_min is not an integer, r_k is rounded to the nearest integer.
"""


def num_rungs(R: float, r_min: float, eta: int) -> int:
    """Return s_max + 1, the number of rungs.

    Raise ValueError if R / r_min is not an integer power of eta.
    """
    raise NotImplementedError


def rung_resources(R: int, r_min: float, eta: int) -> list[int]:
    """Return [r_0, r_1, ..., r_smax] with r_k = r_min * eta**k, as integers.

    The last element is exactly R.
    """
    raise NotImplementedError


def rung_sizes(n: int, eta: int, n_rungs: int) -> list[int]:
    """Return [n_0, n_1, ...] with n_k = floor(n / eta**k), for synchronous SHA."""
    raise NotImplementedError


def budget(sizes: list[int], resources: list[int], N: int) -> float:
    """Return B = sum_k n_k * r_k / N, in full trainings."""
    raise NotImplementedError
