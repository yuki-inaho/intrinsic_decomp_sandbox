import numpy as np
import pytest

from intrinsic_decomp import metrics


def test_si_mse_is_zero_for_scaled_copy():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0.1, 1, size=(10, 12, 3))
    assert metrics.si_mse(gt, gt) == pytest.approx(0, abs=1e-15)
    assert metrics.si_mse(gt, 3.7 * gt) == pytest.approx(0, abs=1e-15)


def test_si_mse_value_for_constant_estimate():
    gt = np.array([[0.0, 1.0]])
    # best alpha*1 fit to (0, 1) is alpha = 0.5, error (0.25 + 0.25)/2
    assert metrics.si_mse(gt, np.ones_like(gt)) == pytest.approx(0.25)


def test_si_mse_respects_mask():
    gt = np.array([[1.0, 2.0, 100.0]])
    est = np.array([[2.0, 4.0, 0.0]])
    mask = np.array([[True, True, False]])
    assert metrics.si_mse(gt, est, mask) == pytest.approx(0, abs=1e-15)


def test_lmse_is_zero_for_locally_scaled_estimate():
    rng = np.random.default_rng(1)
    gt = rng.uniform(0.1, 1, size=(40, 40))
    est = gt.copy()
    est[:20] *= (
        2.0  # each 20x20 window (step 10) at rows 0-19 or 20-39 sees one scale only... except straddling ones
    )
    assert metrics.lmse(gt, gt) == pytest.approx(0, abs=1e-15)
    assert metrics.lmse(gt, est, window=10, step=10) == pytest.approx(0, abs=1e-15)
    assert metrics.lmse(gt, est, window=20, step=10) > 0


def test_lmse_is_normalised():
    rng = np.random.default_rng(2)
    gt = rng.uniform(0.1, 1, size=(30, 30))
    assert 0 < metrics.lmse(gt, np.ones_like(gt)) <= 1


def _judgements():
    pts = [
        {"id": 1, "x": 0.25, "y": 0.5, "opaque": True},
        {"id": 2, "x": 0.75, "y": 0.5, "opaque": True},
        {"id": 3, "x": 0.30, "y": 0.5, "opaque": True},
        {"id": 4, "x": 0.9, "y": 0.9, "opaque": False},
    ]
    comps = [
        {"point1": 1, "point2": 2, "darker": "1", "darker_score": 1.0},  # left darker
        {"point1": 1, "point2": 3, "darker": "E", "darker_score": 0.5},  # same region: equal
        {"point1": 2, "point2": 3, "darker": "1", "darker_score": 2.0},  # wrong label (right is brighter)
        {"point1": 1, "point2": 4, "darker": "2", "darker_score": 9.0},
    ]  # skipped: point 4 not opaque
    return {"intrinsic_points": pts, "intrinsic_comparisons": comps}


def test_whdr_counts_weighted_disagreements():
    r = np.ones((10, 20, 3))
    r[:, :10] = 0.3  # left half darker
    # comparisons 1 and 2 agree, comparison 3 (weight 2) disagrees, comparison 4 skipped
    assert metrics.whdr(r, _judgements()) == pytest.approx(2.0 / 3.5)


def test_whdr_equal_threshold():
    r = np.ones((10, 20, 3))
    r[:, :10] = 0.95  # ratio 1/0.95 < 1.10 -> algorithm says "E"
    # comparison 1 (weight 1, says "1") now disagrees, 2 agrees, 3 (says "1"; alg "E") disagrees
    assert metrics.whdr(r, _judgements()) == pytest.approx(3.0 / 3.5)
