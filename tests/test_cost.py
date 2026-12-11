import pytest

from fraud.cost import best_threshold, cost_report


def test_cost_counts():
    y = [1, 1, 0, 0]
    scores = [0.9, 0.2, 0.8, 0.1]
    amounts = [100, 50, 10, 10]
    r = cost_report(y, scores, amounts, threshold=0.5, review_cost=5)
    assert (r.tp, r.fn, r.fp, r.tn) == (1, 1, 1, 0 + 1)
    # coût = fraude ratée (50) + 2 alertes x 5
    assert r.total_cost == pytest.approx(60)
    assert r.baseline_cost == pytest.approx(150)
    assert r.savings == pytest.approx(90)


def test_best_threshold_beats_no_model(raw):
    import numpy as np

    rng = np.random.default_rng(1)
    scores = raw["Class"] * 0.7 + rng.random(len(raw)) * 0.3
    r = best_threshold(raw["Class"], scores, raw["Amount"], review_cost=5)
    assert r.total_cost < r.baseline_cost
