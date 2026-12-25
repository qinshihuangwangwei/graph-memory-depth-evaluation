"""Diagnostic checks added after review; toy inputs only, no confirmation seeds."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ivrc.mechanism import diffusion

spec = importlib.util.spec_from_file_location(
    "saved_review", Path(__file__).resolve().parents[1] / "scripts/reanalyze_saved.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_executed_diffusion_matches_weighted_transition_and_mass():
    # Unequal row sums distinguish row normalization from mean-degree scaling.
    W = np.array([[0., 1., 3.], [1., 0., 2.], [3., 2., 0.]])
    P = W / W.sum(axis=1, keepdims=True)
    trace = np.array([1., .2, 0.])
    adj = {i: {j: W[i, j] for j in range(3) if W[i, j]} for i in range(3)}
    expected = sum(.7**ell * np.linalg.matrix_power(P, ell).T @ trace for ell in range(1, 4))
    out = diffusion(adj, {0: 1., 1: .2}, 3, .7, 2.)
    actual = np.array([out.get(i, 0.) for i in range(3)])
    np.testing.assert_allclose(actual, expected)
    assert actual.sum() == pytest.approx(trace.sum() * sum(.7**ell for ell in range(1, 4)))
    raw = diffusion(adj, {0: 1., 1: .2}, 3, .7, 2., normalized=False)
    assert not np.allclose(actual, [raw.get(i, 0.) for i in range(3)])


def test_paired_curve_cancels_seed_intercepts():
    # Common seed intercepts must not create uncertainty in curvature or peak.
    y = np.array([2 - (review.X - .5)**2 + shift for shift in range(6)])
    res = review.paired_curve(y, B=200)
    assert res["beta2"] == pytest.approx(-1.)
    np.testing.assert_allclose(res["beta2_ci95"], [-1., -1.], atol=1e-12)
    np.testing.assert_allclose(res["peak_ci95_conditional_negative"], [.5, .5], atol=1e-12)


def test_saved_pairing_rejects_missing_nonfinite_or_conflicting_rows():
    def data(rows, seeds=None):
        return {"seeds": [2, 3] if seeds is None else seeds,
                "conditions": {"NULL": {"mechanism": rows}}}
    with pytest.raises(ValueError, match="Length mismatch"):
        review.saved_array(data([{"far_rec@k": 1.}]), "NULL")
    with pytest.raises(ValueError, match="Nonfinite"):
        review.saved_array(data([{"far_rec@k": 1.}, {"far_rec@k": float("nan")}]), "NULL")
    with pytest.raises(ValueError, match="Row seed"):
        review.saved_array(data([{"seed": 3, "far_rec@k": 1.}, {"seed": 2, "far_rec@k": 0.}]), "NULL")
    with pytest.raises(ValueError, match="duplicate"):
        review.saved_array(data([{}, {}], seeds=[2, 2]), "NULL")
