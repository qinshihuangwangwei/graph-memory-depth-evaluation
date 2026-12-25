"""Cluster-consistent statistical inference with G > 20 Monte Carlo sign-flip.

Target estimand (strictly unified across all CIs, hypothesis tests, and TOST):
    theta_pool = (sum_g S_g) / (sum_g n_g) = sum_g w_g * ybar_g,
where Y_{gj} in {0.0, 0.5, 1.0}, w_g = n_g / N, and g ranges over G_eff
non-empty clusters (n_g > 0).

Separates:
  - H0_sym  (independent cluster deviations symmetric about 0 given n_g):
            exhaustive 2^G exact sign-flip for G_eff <= 20; fixed-seed
            Monte Carlo sign-flip (B = 100,000, conservative (c+1)/(B+1))
            for G_eff > 20.
  - H0_mean (theta_pool = null_value without symmetry assumption):
            ratio-linearized CR1 cluster-t (df = G_eff - 1) and
            ratio-recentered cluster bootstrap (B = 10,000).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest, t as student_t

TOST_PRIMARY_MARGIN = 0.05
TOST_STRICT_MARGIN = 0.03
SIGNFLIP_MIN_G_FOR_005 = 6
EXACT_SIGNFLIP_MAX_G = 20
DEFAULT_MC_SIGNFLIP_REPS = 100_000
DEFAULT_MC_SIGNFLIP_SEED = 20261209


def _group_by_cluster(
    clusters: Sequence[str], vals: Sequence[float]
) -> tuple[list[str], list[np.ndarray]]:
    by_c: dict[str, list[float]] = {}
    for c, v in zip(clusters, vals):
        by_c.setdefault(str(c), []).append(float(v))
    keys = sorted(k for k, arr in by_c.items() if len(arr) > 0)
    groups = [np.asarray(by_c[k], dtype=np.float64) for k in keys]
    return keys, groups


def compute_icc1(groups: list[np.ndarray]) -> dict[str, float | int | None]:
    """One-way random-effects ANOVA ICC(1) for unbalanced cluster sizes."""
    g = len(groups)
    ns = np.array([len(a) for a in groups], dtype=np.float64)
    n_tot = float(ns.sum())
    if g < 2 or n_tot <= g:
        return {"icc1": None, "n_clusters": g, "n_total": int(n_tot), "k0": None}
    grand_mean = float(sum(a.sum() for a in groups) / n_tot)
    ssb = float(sum(len(a) * ((float(a.mean()) - grand_mean) ** 2) for a in groups))
    ssw = float(sum(float(np.sum((a - float(a.mean())) ** 2)) for a in groups))
    msb = ssb / (g - 1.0)
    msw = ssw / (n_tot - g)
    k0 = (n_tot - float(np.sum(ns ** 2)) / n_tot) / (g - 1.0)
    denom = msb + (k0 - 1.0) * msw
    if denom <= 1e-15 or k0 <= 0.0:
        icc = 0.0
    else:
        icc = float((msb - msw) / denom)
    return {"icc1": icc, "n_clusters": g, "n_total": int(n_tot), "k0": float(k0)}


def _cluster_skewness(arr: np.ndarray) -> float | None:
    if len(arr) < 3:
        return None
    sd = float(np.std(arr, ddof=0))
    if sd <= 1e-15:
        return 0.0
    mu = float(np.mean(arr))
    return float(np.mean(((arr - mu) / sd) ** 3))


def _cluster_signflip_test(
    d_g: np.ndarray,
    *,
    exact_max_g: int = EXACT_SIGNFLIP_MAX_G,
    mc_reps: int = DEFAULT_MC_SIGNFLIP_REPS,
    seed_signflip: int = DEFAULT_MC_SIGNFLIP_SEED,
) -> dict[str, Any]:
    """Compute exact (G <= 20) or fixed-seed Monte Carlo (G > 20) cluster sign-flip p-values."""
    g_eff = int(len(d_g))
    t_obs = float(np.sum(d_g))
    if g_eff <= 0:
        return {
            "mode": "empty",
            "n_perm": 0,
            "seed": None,
            "p_two_sided": 1.0,
            "p_greater": 0.5,
            "min_achievable_p_two_sided": 1.0,
        }

    if g_eff <= exact_max_g:
        n_perm = 1 << g_eff
        chunk_size = min(n_perm, 1 << 16)
        col_shifts = np.arange(g_eff, dtype=np.uint32)
        cnt_two = 0
        cnt_gt = 0
        for start in range(0, n_perm, chunk_size):
            end = min(n_perm, start + chunk_size)
            idx = np.arange(start, end, dtype=np.uint32)[:, None]
            signs = np.where(((idx >> col_shifts) & 1) == 1, 1.0, -1.0)
            t_perm = signs @ d_g
            cnt_two += int(np.sum(np.abs(t_perm) >= abs(t_obs) - 1e-12))
            cnt_gt += int(np.sum(t_perm >= t_obs - 1e-12))
        return {
            "mode": f"exact_enum_{n_perm}",
            "n_perm": int(n_perm),
            "seed": None,
            "p_two_sided": float(cnt_two / n_perm),
            "p_greater": float(cnt_gt / n_perm),
            "min_achievable_p_two_sided": float(2.0 / n_perm),
        }

    rng_fl = np.random.default_rng(seed_signflip)
    chunk_size = 25_000
    cnt_two = 0
    cnt_gt = 0
    done = 0
    while done < mc_reps:
        cur = min(chunk_size, mc_reps - done)
        signs = rng_fl.choice(np.array([-1.0, 1.0]), size=(cur, g_eff))
        t_perm = signs @ d_g
        cnt_two += int(np.sum(np.abs(t_perm) >= abs(t_obs) - 1e-12))
        cnt_gt += int(np.sum(t_perm >= t_obs - 1e-12))
        done += cur
    return {
        "mode": f"mc_{mc_reps}",
        "n_perm": int(mc_reps),
        "seed": int(seed_signflip),
        "p_two_sided": float((cnt_two + 1) / (mc_reps + 1)),
        "p_greater": float((cnt_gt + 1) / (mc_reps + 1)),
        "min_achievable_p_two_sided": float(1.0 / (mc_reps + 1)),
    }


def summarize_probe_slice_cluster(
    clusters: Sequence[str],
    vals: Sequence[float],
    *,
    null_value: float = 0.5,
    n_boot_orig: int = 2000,
    seed_orig: int = 777,
    n_boot_stage2: int = 10_000,
    seed_stage2: int = 20261202,
    mc_signflip_reps: int = DEFAULT_MC_SIGNFLIP_REPS,
    seed_signflip: int = DEFAULT_MC_SIGNFLIP_SEED,
    exact_signflip_max_g: int = EXACT_SIGNFLIP_MAX_G,
    tost_primary_margin: float = TOST_PRIMARY_MARGIN,
    tost_strict_margin: float = TOST_STRICT_MARGIN,
) -> dict[str, Any]:
    """Unified cluster-consistent inference on probe-weighted pooled win rate theta_pool."""
    n_total = len(vals)
    if n_total == 0:
        return {"n": 0, "g_eff": 0, "win_rate_pooled": None}

    keys, groups = _group_by_cluster(clusters, vals)
    g_eff = len(groups)
    ns = np.array([len(a) for a in groups], dtype=np.float64)
    sums = np.array([float(a.sum()) for a in groups], dtype=np.float64)
    ybars = sums / ns
    weights = ns / float(n_total)

    theta_pool = float(sums.sum() / float(n_total))
    theta_unw = float(np.mean(ybars))

    vals_arr = np.asarray(vals, dtype=np.float64)
    n_ties = int(np.sum(np.abs(vals_arr - 0.5) < 1e-9))
    k_win = int(np.sum(vals_arr > 0.75))
    k_loss = int(np.sum(vals_arr < 0.25))
    n_resolved = n_total - n_ties

    # 1. Original-protocol cluster bootstrap 95% CI (B=2000, seed=777)
    rng_orig = np.random.default_rng(seed_orig)
    picked_orig = rng_orig.choice(g_eff, size=(n_boot_orig, g_eff), replace=True)
    boot_orig = sums[picked_orig].sum(axis=1) / ns[picked_orig].sum(axis=1)
    ci95_orig = [float(x) for x in np.percentile(boot_orig, [2.5, 97.5])]

    # 2. High-resolution cluster bootstrap (B=10000, seed=20261202)
    rng_s2 = np.random.default_rng(seed_stage2)
    picked_s2 = rng_s2.choice(g_eff, size=(n_boot_stage2, g_eff), replace=True)
    denom_s2 = ns[picked_s2].sum(axis=1)
    boot_s2 = sums[picked_s2].sum(axis=1) / denom_s2
    ci95_boot = [float(x) for x in np.percentile(boot_s2, [2.5, 97.5])]
    ci90_boot = [float(x) for x in np.percentile(boot_s2, [5.0, 95.0])]

    # 3. Null-centered cluster bootstrap p-value under H0_mean
    obs_dev = theta_pool - null_value
    r_null = sums - theta_pool * ns
    delta_null_star = r_null[picked_s2].sum(axis=1) / denom_s2
    p_boot_null_two_sided = float(
        (1 + int(np.sum(np.abs(delta_null_star) >= abs(obs_dev) - 1e-12))) / (n_boot_stage2 + 1)
    )

    # 4. Cluster sign-flip permutation test under H0_sym
    d_g = weights * (ybars - null_value)
    sf_res = _cluster_signflip_test(
        d_g,
        exact_max_g=exact_signflip_max_g,
        mc_reps=mc_signflip_reps,
        seed_signflip=seed_signflip,
    )

    # 5. Ratio-linearized CR1 cluster-t (df = G_eff - 1) under H0_mean
    if g_eff >= 2:
        se_cr = float(math.sqrt((g_eff / (g_eff - 1.0)) * float(np.sum((weights ** 2) * ((ybars - theta_pool) ** 2)))))
        df = g_eff - 1
        t95 = float(student_t.ppf(0.975, df=df))
        t90 = float(student_t.ppf(0.950, df=df))
        ci95_t = [theta_pool - t95 * se_cr, theta_pool + t95 * se_cr]
        ci90_t = [theta_pool - t90 * se_cr, theta_pool + t90 * se_cr]
        if se_cr > 1e-15:
            t_stat = float(obs_dev / se_cr)
            p_t_two_sided = float(2.0 * student_t.sf(abs(t_stat), df=df))
            p_t_greater = float(student_t.sf(t_stat, df=df))
        else:
            t_stat = 0.0 if abs(obs_dev) <= 1e-15 else math.copysign(float("inf"), obs_dev)
            p_t_two_sided = 1.0 if abs(obs_dev) <= 1e-15 else 0.0
            p_t_greater = 0.5 if abs(obs_dev) <= 1e-15 else (0.0 if obs_dev > 0 else 1.0)
    else:
        se_cr, df, t_stat = None, 0, None
        ci95_t, ci90_t = [None, None], [None, None]
        p_t_two_sided, p_t_greater = None, None

    # 6. Leave-one-cluster-out (LOO) stability on theta_pool
    loo_rates: list[float] = []
    if g_eff >= 2:
        tot_sum = float(sums.sum())
        tot_n = float(ns.sum())
        for i in range(g_eff):
            rem_n = tot_n - ns[i]
            if rem_n > 0:
                loo_rates.append(float((tot_sum - sums[i]) / rem_n))
    loo_range = [min(loo_rates), max(loo_rates)] if loo_rates else [theta_pool, theta_pool]

    # 7. Conservative dual-CI TOST assessment
    def _eval_tost(margin: float) -> dict[str, Any]:
        lo_b, hi_b = null_value - margin, null_value + margin
        boot_inside = (ci90_boot[0] >= lo_b) and (ci90_boot[1] <= hi_b)
        t_inside = (
            ci90_t[0] is not None
            and ci90_t[1] is not None
            and (ci90_t[0] >= lo_b)
            and (ci90_t[1] <= hi_b)
        )
        small_cluster_warning = (g_eff <= 9)
        loo_inside_bounds = (loo_range[0] >= lo_b) and (loo_range[1] <= hi_b)

        if g_eff < SIGNFLIP_MIN_G_FOR_005:
            status = "Inconclusive — insufficient evidence to establish equivalence."
            note = f"G_eff={g_eff} < 6: insufficient cluster support for equivalence or sign-flip resolution."
        elif boot_inside and t_inside and not small_cluster_warning:
            status = f"Equivalent within +/-{margin:.2f} (both cluster-bootstrap and cluster-t 90% CIs inside bounds)"
            if g_eff >= 30:
                note = f"G_eff={g_eff} (>= 30 cluster regime)."
            else:
                note = f"G_eff={g_eff} (small-cluster 10-29 regime caveat applies)."
        elif boot_inside and t_inside and small_cluster_warning:
            status = "Inconclusive — insufficient evidence to establish equivalence."
            note = (
                f"Both 90% CIs fall inside +/-{margin:.2f}, but G_eff={g_eff} (6-9 small-cluster regime) "
                f"causes unstable cluster-level variance/quantile estimation; judged conservatively."
            )
        elif (ci95_t[0] is not None and (ci95_t[0] > null_value or ci95_t[1] < null_value)) and (
            ci95_boot[0] > null_value or ci95_boot[1] < null_value
        ):
            status = "Not equivalent (consistent departure from 0.50)"
            note = "Both 95% cluster CIs exclude 0.50."
        else:
            status = "Inconclusive — insufficient evidence to establish equivalence."
            note = (
                f"90% CIs do not conservatively lie inside [{lo_b:.2f}, {hi_b:.2f}] "
                f"(boot_inside={boot_inside}, cluster_t_inside={t_inside}, G_eff={g_eff})."
            )
        return {
            "margin": margin,
            "bounds": [lo_b, hi_b],
            "boot_90ci_inside": bool(boot_inside),
            "cluster_t_90ci_inside": bool(t_inside),
            "small_cluster_warning_g_le_9": bool(small_cluster_warning),
            "loo_point_inside_bounds": bool(loo_inside_bounds),
            "status": status,
            "note": note,
        }

    # 8. Diagnostic tie-fixed i.i.d. binomial reference
    if n_resolved > 0:
        p_binom_iid_two = float(binomtest(k_win, n_resolved, 0.5, alternative="two-sided").pvalue)
        p_binom_iid_gt = float(binomtest(k_win, n_resolved, 0.5, alternative="greater").pvalue)
    else:
        p_binom_iid_two, p_binom_iid_gt = None, None

    return {
        "estimand": "probe_weighted_pooled_win_rate",
        "n": int(n_total),
        "g_eff": int(g_eff),
        "cluster_sizes": {k: int(len(a)) for k, a in zip(keys, groups)},
        "cluster_win_sums": {k: float(s) for k, s in zip(keys, sums)},
        "win_rate_pooled": theta_pool,
        "win_rate_unweighted_cluster_mean_diag": theta_unw,
        "k_win": k_win,
        "k_loss": k_loss,
        "n_ties": n_ties,
        "n_resolved": n_resolved,
        "icc1": compute_icc1(groups),
        "cluster_dev_skewness": _cluster_skewness(ybars - null_value),
        "ci95_boot_orig_2000": ci95_orig,
        "ci95_boot_10000": ci95_boot,
        "ci90_boot_10000": ci90_boot,
        "se_cr_pooled": se_cr,
        "df_cluster_t": df,
        "t_stat_cr": t_stat,
        "ci95_cluster_t": ci95_t,
        "ci90_cluster_t": ci90_t,
        "primary_signflip_H0_sym": {
            "null_hypothesis": "H0_sym: independent cluster deviations D_g = ybar_g - 0.5 symmetric about 0 given cluster sizes n_g",
            "mode": sf_res["mode"],
            "n_perm": sf_res["n_perm"],
            "seed": sf_res["seed"],
            "p_two_sided": sf_res["p_two_sided"],
            "p_greater": sf_res["p_greater"],
            "min_achievable_p_two_sided": sf_res["min_achievable_p_two_sided"],
            "has_005_resolution": bool(g_eff >= SIGNFLIP_MIN_G_FOR_005),
        },
        "robustness_cluster_t_H0_mean": {
            "null_hypothesis": "H0_mean: theta_pool = 0.5 (without cluster-symmetry assumption)",
            "p_two_sided": p_t_two_sided,
            "p_greater": p_t_greater,
        },
        "robustness_boot_null_H0_mean": {
            "null_hypothesis": "H0_mean: theta_pool = 0.5 via ratio-recentered cluster residual bootstrap",
            "n_boot": n_boot_stage2,
            "seed": seed_stage2,
            "p_two_sided": p_boot_null_two_sided,
        },
        "loo_pooled_range": loo_range,
        "tost_primary_005": _eval_tost(tost_primary_margin),
        "tost_strict_003": _eval_tost(tost_strict_margin),
        "diagnostic_iid_binom_tie_fixed": {
            "warning": "Assumes i.i.d. probes (ignores clustering); diagnostic reference only.",
            "k_win": k_win,
            "n_resolved": n_resolved,
            "n_ties": n_ties,
            "p_two_sided": p_binom_iid_two,
            "p_greater": p_binom_iid_gt,
        },
    }
