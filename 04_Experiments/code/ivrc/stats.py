"""Statistical layer for the confirmatory analysis (manuscript Sections 5.6, 9.3).

The analysis unit is the **stream**, not the step: the 1000 steps of one stream are
not 1000 independent observations.  Every function here therefore takes one value
per stream (or one pair of values per stream), so that resampling stream indices is
exactly the paired cluster bootstrap the preregistration specifies
(``B = 10,000``, 95% percentile interval, two primary hypotheses under Holm and
eight secondary comparisons under Benjamini-Hochberg at 0.05).

Design rules
------------
* **Pure functions.**  No global RNG state is touched; the same input and ``seed``
  always give the same numbers.
* **Fail closed.**  Degenerate input (fewer than two observations) yields ``nan``
  rather than an artificially narrow interval, and a failed mixed-model fit returns
  ``{"error": ...}`` instead of plausible-looking coefficients.
* **Non-finite values are dropped and counted.**  ``metrics.Aggregate.summary()``
  legitimately returns ``nan`` when a per-stream denominator is zero (e.g.
  ``far_prec`` on a stream with no far activation), so ``nan`` means "not
  estimable here", not "zero".

Notes
-----
The bootstrap p-value returned by :func:`paired_bootstrap_diff` is a Monte-Carlo
proportion, not an exact p-value: it is quantized in steps of roughly ``2 / B`` and
can be exactly 0 when no resample crosses zero.  Report it as "bootstrap p".
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only, pandas stays an optional import
    import pandas as pd

DEFAULT_B = 10_000
"""Preregistered number of bootstrap resamples (Section 5.6)."""

_MIN_N = 2
"""Fewer observations than this cannot support a variability estimate."""

_CHUNK_ELEMENTS = 2_000_000
"""Cap on bootstrap index-matrix size so memory stays bounded for wide inputs."""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _validate_resamples(B: int, alpha: float) -> int:
    """Validate the bootstrap knobs and return ``B`` as a plain ``int``."""
    try:
        B_int = int(B)
    except (TypeError, ValueError):
        raise ValueError(f"B must be a positive integer, got {B!r}") from None
    if B_int != B or B_int < 1:
        raise ValueError(f"B must be a positive integer, got {B!r}")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must lie strictly inside (0, 1), got {alpha!r}")
    return B_int


def _finite(values: Any) -> np.ndarray:
    """Flatten ``values`` to a 1-D float array with non-finite entries removed."""
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        return arr
    return arr[np.isfinite(arr)]


def _bootstrap_means(x: np.ndarray, B: int, seed: int) -> np.ndarray:
    """Draw ``B`` resample means of ``x`` (indices drawn by ``np.random.default_rng``)."""
    rng = np.random.default_rng(seed)
    n = int(x.size)
    rows = max(1, _CHUNK_ELEMENTS // max(n, 1))
    out = np.empty(B, dtype=float)
    pos = 0
    while pos < B:
        k = min(rows, B - pos)
        idx = rng.integers(0, n, size=(k, n))
        out[pos:pos + k] = x[idx].mean(axis=1)
        pos += k
    return out


def _prepare_pvalues(pvals: Sequence[float]) -> np.ndarray:
    """Return p-values as a 1-D float array, rejecting values outside ``[0, 1]``."""
    arr = np.asarray(list(pvals), dtype=float).ravel()
    bad = np.isfinite(arr) & ((arr < 0.0) | (arr > 1.0))
    if bad.any():
        raise ValueError(f"p-values must lie in [0, 1]; got {arr[bad].tolist()}")
    return arr


# --------------------------------------------------------------------------- #
# bootstrap
# --------------------------------------------------------------------------- #
def bootstrap_ci(
    values: np.ndarray,
    B: int = DEFAULT_B,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of stream-level values.

    Parameters
    ----------
    values
        One value per stream (or per cluster).  The mean is the quantity of
        interest, so aggregate ratios (e.g. a pooled ``far_prec``) must be turned
        into per-stream values first.
    B
        Number of resamples; ``10,000`` is the preregistered value.
    alpha
        Family-wise complement: ``0.05`` gives a 95% interval.
    seed
        Seed for ``np.random.default_rng``.

    Returns
    -------
    (low, high)
        Percentile interval of the bootstrap mean distribution.  Returns
        ``(nan, nan)`` when fewer than two finite observations remain, because a
        one-point "interval" would falsely look like perfect precision.

    Raises
    ------
    ValueError
        If ``B`` is not a positive integer or ``alpha`` is outside ``(0, 1)``.
    """
    B = _validate_resamples(B, alpha)
    x = _finite(values)
    if x.size < _MIN_N:
        return (float("nan"), float("nan"))
    boot = _bootstrap_means(x, B, seed)
    low, high = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def paired_bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    B: int = DEFAULT_B,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired cluster bootstrap for the difference ``a - b`` over streams.

    Element ``i`` of ``a`` and ``b`` must come from the *same* stream, so that
    resampling the pair indices preserves the pairing.  Positions where either
    side is non-finite are dropped pairwise (never list-wise), and the number of
    retained pairs is reported as ``n_pairs``.

    Returns
    -------
    dict
        ``mean_diff`` (observed mean of ``a - b``), ``ci_low``/``ci_high``
        (percentile interval), ``p_two_sided`` and the diagnostics ``n_pairs``,
        ``B`` and ``p_method``.  All numbers are ``nan`` when fewer than two
        pairs survive.

    Notes
    -----
    ``p_two_sided = 2 * min(P(diff* <= 0), P(diff* >= 0))`` over the bootstrap
    distribution, clipped to 1.  This is a bootstrap p-value, **not** an exact
    p-value: it is quantized in steps of about ``2 / B``, equals 0 when no
    resample crosses zero, and equals 1 when the data are identical (every
    resample sits exactly on zero).  Use it for decisions against a curated
    alpha, not for precise reporting.

    Raises
    ------
    ValueError
        If the two arrays differ in length, or if ``B``/``alpha`` are invalid.
    """
    B = _validate_resamples(B, alpha)
    left = np.asarray(a, dtype=float).ravel()
    right = np.asarray(b, dtype=float).ravel()
    if left.size != right.size:
        raise ValueError(
            f"paired input requires equal lengths, got {left.size} and {right.size}"
        )

    mask = np.isfinite(left) & np.isfinite(right)
    diff = left[mask] - right[mask]
    n_pairs = int(diff.size)

    result: dict[str, Any] = {
        "mean_diff": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "p_two_sided": float("nan"),
        "n_pairs": n_pairs,
        "B": B,
        "p_method": "bootstrap_proportion",
    }
    if n_pairs < _MIN_N:
        return result

    boot = _bootstrap_means(diff, B, seed)
    low, high = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    p_low = float(np.mean(boot <= 0.0))
    p_high = float(np.mean(boot >= 0.0))
    result.update(
        mean_diff=float(diff.mean()),
        ci_low=float(low),
        ci_high=float(high),
        p_two_sided=min(1.0, 2.0 * min(p_low, p_high)),
    )
    return result


# --------------------------------------------------------------------------- #
# multiplicity correction
# --------------------------------------------------------------------------- #
def holm(pvals: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the caller's order.

    Used for the two primary hypotheses (H1, H2).  ``nan`` entries stay ``nan``
    and do not count towards ``m``; the adjustment is monotone non-decreasing
    along the sorted p-values and clipped to 1.

    Raises
    ------
    ValueError
        If a finite p-value lies outside ``[0, 1]``.
    """
    arr = _prepare_pvalues(pvals)
    adjusted = np.full(arr.shape, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(arr))
    m = int(finite.size)
    if m == 0:
        return adjusted.tolist()

    p = arr[finite]
    order = np.argsort(p, kind="mergesort")
    factors = m - np.arange(m, dtype=float)
    step = np.minimum(1.0, p[order] * factors)
    step = np.maximum.accumulate(step)
    adjusted[finite[order]] = step
    return adjusted.tolist()


def benjamini_hochberg(pvals: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted p-values, in the caller's order.

    Used for the eight secondary comparisons.  ``nan`` entries stay ``nan`` and
    do not count towards ``m``; the adjustment is monotone non-decreasing along
    the sorted p-values and clipped to 1.

    Raises
    ------
    ValueError
        If a finite p-value lies outside ``[0, 1]``.
    """
    arr = _prepare_pvalues(pvals)
    adjusted = np.full(arr.shape, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(arr))
    m = int(finite.size)
    if m == 0:
        return adjusted.tolist()

    p = arr[finite]
    order = np.argsort(p, kind="mergesort")
    ranks = np.arange(1, m + 1, dtype=float)
    step = np.minimum(1.0, p[order] * m / ranks)
    step = np.minimum.accumulate(step[::-1])[::-1]
    adjusted[finite[order]] = step
    return adjusted.tolist()


# --------------------------------------------------------------------------- #
# mixed effects
# --------------------------------------------------------------------------- #
def mixed_effects_1factor(
    df: "pd.DataFrame",
    dv: str,
    group: str,
    fixed: list[str],
    *,
    reml: bool = True,
) -> dict[str, Any]:
    """Random-intercept linear mixed model with one grouping factor.

    Fits ``dv ~ 1 + fixed...`` with a per-``group`` random intercept, i.e. the
    stream (or seed) level dependence the paired bootstrap is cross-checked
    against.  ``statsmodels`` and ``pandas`` are optional imports: a missing or
    broken installation returns ``{"error": ...}`` rather than raising.

    Parameters
    ----------
    df
        Long-format dataframe: one row per observation.
    dv
        Numeric dependent-variable column.
    group
        Grouping column (``stream`` or ``seed``); must have at least two levels,
        otherwise the random intercept is unidentified and an error is returned.
    fixed
        Column names entered as fixed effects.  Names must be valid Python
        identifiers because they are interpolated into the formula.
    reml
        Fit by REML (default).  Use ``reml=False`` (ML) when comparing nested
        fixed effects by likelihood ratio.

    Returns
    -------
    dict
        ``coef``, ``se`` and ``p`` are dicts keyed by term name (including
        ``"Intercept"``); ``n_obs``, ``n_groups``, ``converged``, ``formula``,
        ``group_var`` and ``dv`` describe the fit.  Non-convergence sets
        ``converged`` to ``False`` and keeps the numbers for inspection; a fit
        whose coefficients or standard errors are non-finite additionally
        returns an ``"error"`` key.

    Raises
    ------
    ValueError, TypeError
        Only for caller errors: unknown, duplicate or non-identifier column
        names, an empty ``fixed`` list, or ``fixed`` passed as a bare string.
        Data problems (too few groups, non-numeric or constant dependent
        variable, unidentified variance component) return ``{"error": ...}``.
    """
    if isinstance(fixed, str):
        raise TypeError("fixed must be a sequence of column names, not a single string")
    fixed = list(fixed)
    if not fixed:
        raise ValueError("at least one fixed effect is required")

    columns = [dv, group, *fixed]
    if len(set(columns)) != len(columns):
        raise ValueError(f"duplicate column references in {columns}")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"columns not found in the dataframe: {missing}")
    bad_names = [c for c in columns if not str(c).isidentifier()]
    if bad_names:
        raise ValueError(f"column names must be valid Python identifiers: {bad_names}")

    result: dict[str, Any] = {
        "coef": {},
        "se": {},
        "p": {},
        "n_obs": 0,
        "n_groups": 0,
        "converged": False,
        "formula": f"{dv} ~ {' + '.join(fixed)}",
        "group_var": group,
        "dv": dv,
    }

    try:
        import statsmodels.formula.api as smf
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
    except Exception as exc:  # ImportError or a broken install
        return {"error": f"statsmodels is unavailable: {type(exc).__name__}: {exc}", **result}

    data = df.loc[:, columns].dropna()
    n_obs = int(len(data))
    n_groups = int(data[group].nunique()) if n_obs else 0
    result.update(n_obs=n_obs, n_groups=n_groups)
    if n_obs < 2 or n_groups < 2:
        return {
            "error": (
                "not enough data for a random-intercept model: "
                f"n_obs={n_obs}, n_groups={n_groups} (need >= 2 of each)"
            ),
            **result,
        }

    try:
        dv_values = data[dv].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return {"error": f"dependent variable {dv!r} is not numeric", **result}
    if not np.isfinite(dv_values).all():
        return {"error": f"dependent variable {dv!r} contains non-finite values", **result}

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = smf.mixedlm(result["formula"], data=data, groups=data[group])
            fit = model.fit(reml=bool(reml))
    except Exception as exc:
        return {"error": f"MixedLM fit failed: {type(exc).__name__}: {exc}", **result}

    try:
        params = fit.fe_params
        coef = {str(k): float(v) for k, v in params.items()}
        se = {str(k): float(fit.bse_fe[k]) for k in params.index}
        pvals = {str(k): float(fit.pvalues[k]) for k in params.index}
    except Exception as exc:
        return {"error": f"could not read MixedLM results: {type(exc).__name__}: {exc}", **result}

    flag = getattr(fit, "converged", None)
    if flag is None:  # older statsmodels: fall back to the emitted warnings
        flag = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    converged = bool(flag)

    result.update(coef=coef, se=se, p=pvals, converged=converged)
    if not all(np.isfinite(v) for v in coef.values()) or not all(
        np.isfinite(v) for v in se.values()
    ):
        return {
            "error": "MixedLM produced non-finite coefficients or standard errors (degenerate fit)",
            **result,
        }
    return result


# --------------------------------------------------------------------------- #
# effect size
# --------------------------------------------------------------------------- #
def effect_size_delta_r2(r2_full: float, r2_reduced: float) -> float:
    """Incremental :math:`R^2` of the full model over the reduced model.

    ``Delta R^2 = R^2_full - R^2_reduced``.  Returns ``nan`` when either input is
    non-finite.  A negative value is *not* clamped: it means the reduced model
    fitted better, which is a real diagnostic (unstable or over-parameterized
    model) rather than something to hide.
    """
    full = float(r2_full)
    reduced = float(r2_reduced)
    if not (np.isfinite(full) and np.isfinite(reduced)):
        return float("nan")
    return full - reduced


def cohens_f2(delta_r2: float, r2_full: float) -> float:
    """Cohen's :math:`f^2` for an :math:`R^2` increment: ``dR2 / (1 - R2_full)``.

    Returns ``nan`` when either input is non-finite or when ``r2_full >= 1``
    (the denominator vanishes and the effect size is undefined).
    """
    delta = float(delta_r2)
    full = float(r2_full)
    if not (np.isfinite(delta) and np.isfinite(full)):
        return float("nan")
    denominator = 1.0 - full
    if denominator <= 0.0:
        return float("nan")
    return delta / denominator


def quadratic_peak(x: Sequence[float], y: Sequence[float]) -> dict:
    """Fit y = b2*x^2 + b1*x + b0 and locate the peak.

    Returns beta1, beta2, peak (=-b1/(2*b2), only meaningful when beta2<0), R^2
    and curvature_negative.  Finite pairs only; fewer than 3 finite points
    returns {"error": "too few points"} (fail closed).
    """
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    if len(xs) < 3:
        return {"error": "too few points", "n": int(len(xs))}
    A = np.column_stack([xs ** 2, xs, np.ones_like(xs)])
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    b2, b1, b0 = (float(c) for c in coef)
    pred = A @ coef
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    peak = -b1 / (2.0 * b2) if b2 != 0 else float("nan")
    return {"beta2": b2, "beta1": b1, "beta0": b0, "peak": peak,
            "curvature_negative": b2 < 0, "r2": r2, "n": int(len(xs))}
