"""Tests for exact match and per-attribute accuracy."""

import pytest

from article_tagging.evaluation.metrics import (
    compute_metrics,
    exact_match,
    load_eval_result,
    per_attribute_accuracy,
    save_eval_result,
)

GT = [
    {"masterCategory": "Apparel", "articleType": "Tshirts"},
    {"masterCategory": "Footwear", "articleType": "Sneakers"},
]


def test_exact_match_ignores_case_and_spaces():
    preds = [
        {"masterCategory": " apparel", "articleType": "TSHIRTS "},
        {"masterCategory": "Footwear", "articleType": "Sneakers"},
    ]
    assert exact_match(preds, GT) == 1.0


def test_exact_match_needs_every_key():
    preds = [
        {"masterCategory": "Apparel"},  # missing key
        {"masterCategory": "Footwear", "articleType": "Sneakers", "extra": "x"},  # extra key
    ]
    assert exact_match(preds, GT) == 0.0


def test_exact_match_length_mismatch():
    with pytest.raises(ValueError):
        exact_match([{}], GT)
    assert exact_match([], []) == 0.0


def test_per_attribute_accuracy_counts_missing_as_wrong():
    preds = [
        {"masterCategory": "Apparel"},
        {"masterCategory": "Apparel", "articleType": "Sneakers"},
    ]
    acc = per_attribute_accuracy(preds, GT, ["masterCategory", "articleType"])
    assert acc == {"masterCategory": 0.5, "articleType": 0.5}


def test_compute_metrics_category_breakdown(tmp_path):
    preds = [GT[0], {"masterCategory": "Footwear", "articleType": "Heels"}]
    result = compute_metrics(preds, GT, ["masterCategory", "articleType"], "masterCategory")
    assert result.exact_match == 0.5
    assert result.category_breakdown == {"Apparel": 1.0, "Footwear": 0.0}
    assert result.total_samples == 2

    path = tmp_path / "out" / "eval_result.json"
    save_eval_result(result, path)
    assert load_eval_result(path) == result
