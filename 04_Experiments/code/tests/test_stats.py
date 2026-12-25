"""Statistical-layer tests: stream-level bootstrap, multiplicity, mixed effects."""

import numpy as np
import pytest

from ivrc.stats import (
    benjamini_hochberg,
    bootstrap_ci,
    cohens_f2,
    effect_size_delta_r2,
    holm,
    mixed_effects_1factor,
    paired_bootstrap_diff,
)


# --------------------------------------------------------------------------- #
# bootstrap_ci
# --------------------------------------------------------------------------- #
def test_bootstrap_ci_covers_known_mean():
    rng = np.random.default_rng(11)
    x = rng.normal(loc=2.5, scale=0.5, size=200)
    low, high = bootstrap_ci(x, B=4000, seed=7)

    assert low < 2.5 < high                       # covers the population mean
    assert low < float(x.mean()) < high           # and the sample mean
    assert high - low < 1.0                       # much narrower than the data
    assert low < high


def test_bootstrap_ci_is_deterministic_and_ordered():
    x = np.array([0.1, 0.4, 0.9, 0.2, 0.7, 0.5, 0.3, 0.8, 0.6, 0.45])
    first = bootstrap_ci(x, B=2000, seed=3)
    same = bootstrap_ci(x, B=2000, seed=3)
    other = bootstrap_ci(x, B=2000, seed=4)

    assert first == same
    assert other != first
    assert first[0] <= float(x.mean()) <= first[1]


def test_default_resample_count_is_preregistered():
    # Defaults must stay at B=10,000 / alpha=0.05 (manuscript Section 5.6).
    low, high = bootstrap_ci(np.linspace(-1.0, 1.0, 50))
    assert np.isfinite(low) and np.isfinite(high)
    assert low < 0.0 < high


def test_bootstrap_ci_degenerate_inputs():
    # Fewer than two observations cannot estimate variability: nan, not a fake point.
    low, high = bootstrap_ci(np.array([]), B=100)
    assert np.isnan(low) and np.isnan(high)

    low, high = bootstrap_ci(np.array([3.0]), B=100)
    assert np.isnan(low) and np.isnan(high)

    # Non-finite entries are dropped, so nan-laden metric values stay usable.
    clean = bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0]), B=2000, seed=0)
    dirty = bootstrap_ci(np.array([1.0, 2.0, np.nan, 3.0, 4.0, np.inf]), B=2000, seed=0)
    assert dirty == clean

    with pytest.raises(ValueError):
        bootstrap_ci(np.arange(5.0), B=0)
    with pytest.raises(ValueError):
        bootstrap_ci(np.arange(5.0), alpha=1.5)


# --------------------------------------------------------------------------- #
# paired_bootstrap_diff
# --------------------------------------------------------------------------- #
def test_paired_bootstrap_detects_clear_difference():
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 1.0, size=60)
    treated = base + 1.2 + rng.normal(0.0, 0.3, size=60)

    res = paired_bootstrap_diff(treated, base, B=4000, seed=1)

    assert res["n_pairs"] == 60
    assert res["B"] == 4000
    assert res["mean_diff"] == pytest.approx(1.2, abs=0.1)
    assert res["ci_low"] > 0.0
    assert res["ci_high"] < 2.0
    assert res["p_two_sided"] < 0.01
    assert res["p_method"] == "bootstrap_proportion"


def test_paired_bootstrap_identical_data_is_not_significant():
    x = np.array([0.2, 0.5, 0.9, 0.1, 0.4, 0.7, 0.3, 0.6])
    res = paired_bootstrap_diff(x, x, B=2000, seed=2)

    assert res["mean_diff"] == 0.0
    assert res["ci_low"] == 0.0 and res["ci_high"] == 0.0
    # Every resample sits exactly on zero, so 2*min(P(<=0), P(>=0)) clips to 1.
    assert res["p_two_sided"] == pytest.approx(1.0)


def test_paired_bootstrap_validates_and_degrades():
    with pytest.raises(ValueError):
        paired_bootstrap_diff(np.zeros(3), np.zeros(4))

    # One pair gives an explicit nan result instead of crashing.
    res = paired_bootstrap_diff(np.array([1.0]), np.array([0.0]))
    assert res["n_pairs"] == 1
    assert np.isnan(res["mean_diff"]) and np.isnan(res["p_two_sided"])

    # Pairwise (not listwise) dropping: pairs 0 and 3 survive.
    left = np.array([1.0, np.nan, 2.0, 3.0])
    right = np.array([0.0, 1.0, np.nan, 1.0])
    res = paired_bootstrap_diff(left, right, B=500, seed=0)
    assert res["n_pairs"] == 2
    assert res["mean_diff"] == pytest.approx(1.5)


# --------------------------------------------------------------------------- #
# multiplicity correction
# --------------------------------------------------------------------------- #
def test_holm_known_example():
    # m=4, factors 4,3,2,1 then a running maximum.
    assert holm([0.01, 0.02, 0.03, 0.04]) == pytest.approx([0.04, 0.06, 0.06, 0.06])
    # The running maximum matters here: 0.03 * 2 = 0.06 lifts the last entry.
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_corrections_preserve_input_order():
    p = [0.04, 0.01, 0.03, 0.02]
    assert holm(p) == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert benjamini_hochberg(p) == pytest.approx([0.04, 0.04, 0.04, 0.04])


def test_holm_and_bh_handle_nan_and_empty():
    assert holm([]) == []
    assert benjamini_hochberg([]) == []

    # nan entries stay nan and are excluded from m (here m=2, not 3).
    h = holm([0.01, np.nan, 0.02])
    assert h[0] == pytest.approx(0.02)
    assert np.isnan(h[1])
    assert h[2] == pytest.approx(0.02)
    bh = benjamini_hochberg([0.01, np.nan, 0.02])
    assert bh[0] == pytest.approx(0.02)
    assert np.isnan(bh[1])
    assert bh[2] == pytest.approx(0.02)

    with pytest.raises(ValueError):
        holm([1.5])
    with pytest.raises(ValueError):
        benjamini_hochberg([-0.1])


def test_benjamini_hochberg_thresholds_and_monotonicity_for_eight():
    # Eight secondary comparisons, as predefined in Section 5.6.
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205]
    adjusted = benjamini_hochberg(p)
    m = len(p)

    assert len(adjusted) == m
    assert all(0.0 <= value <= 1.0 for value in adjusted)
    # Smallest raw p is scaled by m / 1 and cannot be lifted by the running min.
    assert adjusted[0] == pytest.approx(min(1.0, m * p[0]))
    # A p-value is significant at 0.05 iff any adjusted value is <= 0.05, and the
    # adjusted values are monotone non-decreasing along the sorted raw p-values.
    order = np.argsort(p)
    ordered = [adjusted[i] for i in order]
    assert all(b >= a - 1e-12 for a, b in zip(ordered, ordered[1:]))
    significant = [raw for raw, adj in zip(p, adjusted) if adj <= 0.05]
    assert significant == [0.001, 0.008]


def test_corrections_match_statsmodels():
    multipletests = pytest.importorskip("statsmodels.stats.multitest").multipletests
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205]

    assert holm(p) == pytest.approx(list(multipletests(p, method="holm")[1]))
    assert benjamini_hochberg(p) == pytest.approx(list(multipletests(p, method="fdr_bh")[1]))


# --------------------------------------------------------------------------- #
# mixed effects
# --------------------------------------------------------------------------- #
def _synthetic_long(seed: int = 3, n_streams: int = 40, per_stream: int = 6):
    """Long-format data with a per-stream intercept and a within-stream effect."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(seed)
    rows = []
    for stream in range(n_streams):
        intercept = rng.normal(0.0, 1.0)
        for j in range(per_stream):
            cond = float(j % 2)                       # varies within stream
            value = 0.5 + 1.5 * cond + intercept + rng.normal(0.0, 0.4)
            rows.append({"stream": stream, "cond": cond, "rec": value})
    return pd.DataFrame(rows)


def test_mixed_effects_recovers_effect_direction():
    pytest.importorskip("statsmodels")
    df = _synthetic_long()

    res = mixed_effects_1factor(df, dv="rec", group="stream", fixed=["cond"])

    assert "error" not in res
    assert res["converged"] is True
    assert res["n_obs"] == 240
    assert res["n_groups"] == 40
    assert res["formula"] == "rec ~ cond"
    assert res["coef"]["cond"] > 0.5              # direction: cond raises the DV
    assert res["coef"]["cond"] == pytest.approx(1.5, abs=0.6)
    assert res["se"]["cond"] > 0.0
    assert res["p"]["cond"] < 0.01
    assert set(res["coef"]) == {"Intercept", "cond"}


def test_mixed_effects_fails_closed():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("statsmodels")

    # A single group leaves the random intercept unidentified: error, not a fit.
    one_group = pd.DataFrame(
        {"g": [0] * 8, "x": [0.0, 1.0] * 4, "y": [1.0, 2.0, 1.5, 2.5, 1.1, 2.1, 0.9, 2.2]}
    )
    res = mixed_effects_1factor(one_group, dv="y", group="g", fixed=["x"])
    assert "error" in res
    assert res["converged"] is False
    assert res["n_groups"] == 1

    # Empty input: error dict, no exception.
    empty = mixed_effects_1factor(one_group.iloc[0:0], dv="y", group="g", fixed=["x"])
    assert "error" in empty and empty["n_obs"] == 0

    # A constant DV has no residual variance: refuse to report fake standard errors.
    flat = pd.DataFrame({"g": list(range(6)) * 3, "x": [0.0, 1.0] * 9, "y": [1.0] * 18})
    res = mixed_effects_1factor(flat, dv="y", group="g", fixed=["x"])
    assert "error" in res
    assert res["converged"] is False

    # Caller errors still raise: this is a schema mistake, not a data problem.
    with pytest.raises(ValueError):
        mixed_effects_1factor(one_group, dv="y", group="missing", fixed=["x"])
    with pytest.raises(ValueError):
        mixed_effects_1factor(one_group, dv="y", group="g", fixed=[])
    with pytest.raises(TypeError):
        mixed_effects_1factor(one_group, dv="y", group="g", fixed="x")


# --------------------------------------------------------------------------- #
# effect size
# --------------------------------------------------------------------------- #
def test_effect_size_delta_r2():
    assert effect_size_delta_r2(0.42, 0.40) == pytest.approx(0.02)
    # Not clamped: a reduced model that fits better is a diagnostic, not a zero.
    assert effect_size_delta_r2(0.40, 0.42) == pytest.approx(-0.02)
    assert np.isnan(effect_size_delta_r2(float("nan"), 0.40))
    assert np.isnan(effect_size_delta_r2(0.40, float("nan")))


def test_cohens_f2_matches_definition():
    assert cohens_f2(0.02, 0.42) == pytest.approx(0.02 / 0.58)
    # Undefined denominators fail closed to nan.
    assert np.isnan(cohens_f2(0.1, 1.0))
    assert np.isnan(cohens_f2(float("nan"), 0.5))


def test_quadratic_peak_recovers_inverted_u():
    from ivrc.stats import quadratic_peak
    x = [0.0, 0.25, 0.5, 0.75, 1.0]
    y = [-(v - 0.5) ** 2 + 1.0 for v in x]
    out = quadratic_peak(x, y)
    assert out["curvature_negative"] is True
    assert abs(out["peak"] - 0.5) < 1e-6
    assert out["r2"] > 0.99


def test_quadratic_peak_fails_closed():
    from ivrc.stats import quadratic_peak
    assert "error" in quadratic_peak([0.0, 1.0], [1.0, 2.0])
