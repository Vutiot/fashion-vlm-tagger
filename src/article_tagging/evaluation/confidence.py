"""Confidence intervals for accuracy metrics.

Pure-Python so that reports can be recomputed from saved predictions without
any numerical dependencies.
"""

from __future__ import annotations

import math
import random

Z_95 = 1.959963984540054


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Unlike the normal approximation, it behaves at 0% and 100% and for the
    small per-category groups in the test split.

    Args:
        successes: Number of correct samples.
        total: Number of samples.
        z: Normal quantile (default: two-sided 95%).

    Returns:
        ``(low, high)`` as fractions; ``(0.0, 1.0)`` when *total* is 0.
    """
    if not 0 <= successes <= total:
        msg = f"successes ({successes}) must be between 0 and total ({total})"
        raise ValueError(msg)
    if total == 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == total else min(1.0, centre + half)
    return low, high


def paired_bootstrap_diff(
    correct_a: list[bool],
    correct_b: list[bool],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Percentile bootstrap for ``accuracy(b) - accuracy(a)`` on the same samples.

    Resampling examples (not systems) keeps the pairing, so shared example
    difficulty does not inflate the interval.

    Returns:
        ``(difference, low, high)`` with a 95% interval.
    """
    if len(correct_a) != len(correct_b):
        msg = f"paired lists differ in length ({len(correct_a)} vs {len(correct_b)})"
        raise ValueError(msg)
    if not correct_a:
        msg = "cannot compare empty results"
        raise ValueError(msg)
    deltas = [int(b) - int(a) for a, b in zip(correct_a, correct_b, strict=True)]
    n = len(deltas)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(n_resamples))
    low = means[int(0.025 * n_resamples)]
    high = means[min(n_resamples - 1, int(0.975 * n_resamples))]
    return sum(deltas) / n, low, high
