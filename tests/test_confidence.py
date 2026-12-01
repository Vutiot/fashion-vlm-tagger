"""Tests for confidence-interval helpers."""

import pytest

from article_tagging.evaluation.confidence import paired_bootstrap_diff, wilson_interval


def test_wilson_known_value():
    low, high = wilson_interval(29, 50)
    assert low == pytest.approx(0.4423, abs=1e-3)
    assert high == pytest.approx(0.7062, abs=1e-3)


def test_wilson_edges():
    assert wilson_interval(0, 50)[0] == 0.0
    assert wilson_interval(50, 50)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_wilson_narrows_with_samples():
    small, large = wilson_interval(29, 50), wilson_interval(1880, 3241)
    assert large[1] - large[0] < (small[1] - small[0]) / 5


def test_paired_bootstrap():
    a, b = [False] * 50 + [True] * 50, [True] * 100
    diff, low, high = paired_bootstrap_diff(a, b)
    assert diff == 0.5
    assert 0.35 < low < 0.5 < high < 0.65
    assert paired_bootstrap_diff(a, a) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap_diff([True], [])
