"""Small-cluster (G = 10 conversations) statistical inference engine for Experiment 4.

Strict statistical guarantees:
  1. Independent inference unit is ALWAYS Conversation (G = 10). Never inflates N
     using QA counts, candidate pairs, or Monte Carlo rewiring seeds.
  2. Exhaustive 2^G (2^10 = 1,024) sign-flip permutation test explicitly declares its
     exact null H0_sym (independent cluster deviations symmetric about 0 given cluster
     sizes; sign exchangeability) and is NEVER labeled an unconditional exact test for
     the mean null H0_mean.
  3. Outputs ALL 10 per-conversation raw scores, cluster sizes, effect differences,
     direction counts, weighted pooled mean, unweighted mean, median difference,
     Hodges-Lehmann estimate, CR1 cluster-t 95%/90% CIs (df=G-1), cluster bootstrap CIs,
     and Wild Cluster Bootstrap (Rademacher & Webb 6-point weights) strictly designated
     as auxiliary robustness analysis.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import t as student_t

from exp4_hetero_agent_audit.config import (
    BOOT_REPS,
    SEED_STATS,
    TOST_PRIMARY_MARGIN,
    WILD_BOOT_REPS,
)

# Webb (2023) 6-point wild cluster bootstrap weights optimized for small G <= 12
WEBB_6_WEIGHTS = np.array(
    [
        -np.sqrt(1.5),
        -np.sqrt(1.0),
        -np.sqrt(0.5),
        +np.sqrt(0.5),
        +np.sqrt(1.0),
        +np.sqrt(1.5),
    ],
    dtype=np.float64,
)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni FWER adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Step-up Benjamini-Hochberg FDR q-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    q_vals = [0.0] * m
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        orig_idx, p = indexed[rev_rank]
        val = min(1.0, float(p) * m / (rev_rank + 1))
        running_min = min(running_min, val)
        q_vals[orig_idx] = running_min
    return q_vals


def hodges_lehmann_1sample(vals: np.ndarray) -> float:
    """Hodges-Lehmann median of Walsh averages (x_i + x_j)/2 for i <= j."""
    x = np.asarray(vals, dtype=np.float64)
    n = len(x)
    if n == 0:
        return float("nan")
    walsh = [0.5 * (x[i] + x[j]) for i in range(n) for j in range(i, n)]
    return float(np.median(walsh))


def _group_by_cluster(
    clusters: Sequence[str],
    values: Sequence[float],
) -> tuple[list[str], list[np.ndarray]]:
    by_c: dict[str, list[float]] = {}
    for c, v in zip(clusters, values):
        by_c.setdefault(str(c), []).append(float(v))
    keys = sorted(k for k, arr in by_c.items() if len(arr) > 0)
    return keys, [np.asarray(by_c[k], dtype=np.float64) for k in keys]


def _wild_cluster_bootstrap_t(
    d_g: np.ndarray,
    weights_vec: np.ndarray,
    *,
    boot_reps: int = WILD_BOOT_REPS,
    weight_scheme: str = "rademacher",
    seed: int = SEED_STATS,
) -> dict[str, Any]:
    """Wild Cluster Bootstrap p-value (studentized t-statistic) on G cluster deviations.

    Under H0_mean: E[Delta] = 0, centers cluster contributions at observed weighted mean
    theta_hat = sum(w_g * d_g) -> residual e_g = d_g - theta_hat, multiplies by wild
    weights v_g*, and compares |t*| >= |t_obs|.
    """
    g = len(d_g)
    if g < 2:
        return {"p_wild": float("nan"), "weight_scheme": weight_scheme, "boot_reps": boot_reps}

    w = weights_vec / float(np.sum(weights_vec))
    theta_hat = float(np.sum(w * d_g))
    # CR1 cluster-robust SE for ratio/weighted mean
    cr1_factor = g / (g - 1.0)
    resid = d_g - theta_hat
    se_obs = float(np.sqrt(cr1_factor * np.sum((w * resid) ** 2)))
    if se_obs <= 1e-15:
        t_obs = 0.0 if abs(theta_hat) <= 1e-15 else float("inf")
    else:
        t_obs = theta_hat / se_obs

    rng = np.random.default_rng(seed)
    if weight_scheme == "rademacher":
        v = rng.choice(np.array([-1.0, 1.0]), size=(boot_reps, g))
    elif weight_scheme == "webb6":
        v = rng.choice(WEBB_6_WEIGHTS, size=(boot_reps, g))
    else:
        raise ValueError(f"Unknown wild weight_scheme: {weight_scheme}")

    # Impose H0: d_g* = v_g* * resid_g
    d_star = v * resid[None, :]
    theta_star = d_star @ w
    resid_star = d_star - theta_star[:, None]
    se_star = np.sqrt(cr1_factor * np.sum((resid_star * w[None, :]) ** 2, axis=1))

    valid = se_star > 1e-15
    t_star = np.zeros(boot_reps, dtype=np.float64)
    t_star[valid] = theta_star[valid] / se_star[valid]
    t_star[~valid] = np.where(np.abs(theta_star[~valid]) <= 1e-15, 0.0, np.inf)

    p_wild = float((1 + int(np.sum(np.abs(t_star) >= abs(t_obs) - 1e-12))) / (boot_reps + 1))
    return {
        "p_wild": p_wild,
        "t_obs_cr1": float(t_obs),
        "weight_scheme": weight_scheme,
        "boot_reps": boot_reps,
        "role": "AUXILIARY_ROBUSTNESS_ANALYSIS",
    }


def summarize_cluster_inference(
    clusters: Sequence[str],
    values: Sequence[float],
    *,
    null_value: float = 0.0,
    estimand_name: str = "diff",
    boot_reps: int = BOOT_REPS,
    wild_reps: int = WILD_BOOT_REPS,
    seed: int = SEED_STATS,
    tost_margin: float | None = None,
) -> dict[str, Any]:
    """Unified G-cluster inference for either:
      - One-sample test vs `null_value` (e.g., pairwise win rate vs 0.50), OR
      - Paired difference test vs `null_value = 0.0` (e.g., MRR_A - MRR_B or DiD I_g).
    """
    n_total = len(values)
    if n_total == 0:
        return {"n_obs": 0, "g_eff": 0, "pooled_mean": None}

    keys, groups = _group_by_cluster(clusters, values)
    g_eff = len(groups)
    ns = np.array([len(a) for a in groups], dtype=np.float64)
    sums = np.array([float(a.sum()) for a in groups], dtype=np.float64)
    ybars = sums / ns
    weights = ns / float(n_total)

    # Estimands
    theta_pool = float(sums.sum() / float(n_total))
    theta_unw = float(np.mean(ybars))
    devs = ybars - null_value
    median_cluster = float(np.median(ybars))
    median_dev = float(np.median(devs))
    hl_dev = hodges_lehmann_1sample(devs)

    # Effect directions across the G clusters
    n_pos = int(np.sum(devs > 1e-12))
    n_neg = int(np.sum(devs < -1e-12))
    n_zero = int(g_eff - n_pos - n_neg)

    # 1. Primary test: Exhaustive 2^G cluster sign-flip permutation test
    #    Test statistic: weighted sum T = sum_g w_g * (ybar_g - null_value) = theta_pool - null_value
    d_w = weights * devs
    t_obs_flip = float(np.sum(d_w))
    if g_eff <= 16:
        n_perm = 1 << g_eff
        bits = (np.arange(n_perm, dtype=np.uint32)[:, None] >> np.arange(g_eff, dtype=np.uint32)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        t_perm = signs @ d_w
        p_flip_two_sided = float(np.mean(np.abs(t_perm) >= abs(t_obs_flip) - 1e-12))
        p_flip_min_possible = float(2.0 / n_perm)
    else:
        rng_f = np.random.default_rng(seed + 1)
        signs = rng_f.choice(np.array([-1.0, 1.0]), size=(boot_reps, g_eff))
        t_perm = signs @ d_w
        p_flip_two_sided = float((1 + np.sum(np.abs(t_perm) >= abs(t_obs_flip) - 1e-12)) / (boot_reps + 1))
        p_flip_min_possible = float(1.0 / (boot_reps + 1))

    # Also compute unweighted conversation-level sign-flip p-value for transparency
    t_obs_unw = float(np.mean(devs))
    if g_eff <= 16:
        t_perm_unw = (signs @ devs) / g_eff
        p_flip_unw = float(np.mean(np.abs(t_perm_unw) >= abs(t_obs_unw) - 1e-12))
    else:
        p_flip_unw = float("nan")

    # 2. CR1 cluster-t (df = G_eff - 1) for H0_mean: theta_pool = null_value
    if g_eff >= 2:
        cr1_var = (g_eff / (g_eff - 1.0)) * float(np.sum((weights * (ybars - theta_pool)) ** 2))
        se_cr1 = float(np.sqrt(max(cr1_var, 0.0)))
        df = g_eff - 1
        if se_cr1 > 1e-15:
            t_stat = (theta_pool - null_value) / se_cr1
            p_t = float(2.0 * student_t.sf(abs(t_stat), df=df))
            t_crit95 = float(student_t.ppf(0.975, df=df))
            t_crit90 = float(student_t.ppf(0.95, df=df))
            ci95_t = [theta_pool - t_crit95 * se_cr1, theta_pool + t_crit95 * se_cr1]
            ci90_t = [theta_pool - t_crit90 * se_cr1, theta_pool + t_crit90 * se_cr1]
        else:
            t_stat = 0.0 if abs(theta_pool - null_value) <= 1e-15 else float("inf")
            p_t = 1.0 if abs(theta_pool - null_value) <= 1e-15 else 0.0
            ci95_t = [theta_pool, theta_pool]
            ci90_t = [theta_pool, theta_pool]
    else:
        se_cr1 = float("nan")
        t_stat = float("nan")
        p_t = float("nan")
        ci95_t = [float("nan"), float("nan")]
        ci90_t = [float("nan"), float("nan")]

    # 3. Cluster bootstrap (B = 10,000) CIs and ratio-centered H0_mean p-value
    rng_b = np.random.default_rng(seed)
    picked = rng_b.choice(g_eff, size=(boot_reps, g_eff), replace=True)
    denom_b = ns[picked].sum(axis=1)
    boot_theta = sums[picked].sum(axis=1) / denom_b
    ci95_boot = [float(x) for x in np.percentile(boot_theta, [2.5, 97.5])]
    ci90_boot = [float(x) for x in np.percentile(boot_theta, [5.0, 95.0])]

    r_null = sums - theta_pool * ns
    delta_null = r_null[picked].sum(axis=1) / denom_b
    p_boot_null = float(
        (1 + int(np.sum(np.abs(delta_null) >= abs(theta_pool - null_value) - 1e-12))) / (boot_reps + 1)
    )

    # 4. Auxiliary robustness: Wild Cluster Bootstrap (Rademacher + Webb 6-point)
    wild_rad = _wild_cluster_bootstrap_t(
        devs, weights, boot_reps=wild_reps, weight_scheme="rademacher", seed=seed + 101
    )
    wild_webb = _wild_cluster_bootstrap_t(
        devs, weights, boot_reps=wild_reps, weight_scheme="webb6", seed=seed + 202
    )

    # 5. Optional conservative dual-CI TOST (explicitly noting low power at G=10)
    tost_report: dict[str, Any] | None = None
    if tost_margin is not None and g_eff >= 2:
        lo_b, hi_b = null_value - tost_margin, null_value + tost_margin
        boot_in = (ci90_boot[0] > lo_b) and (ci90_boot[1] < hi_b)
        t_in = (ci90_t[0] > lo_b) and (ci90_t[1] < hi_b)
        tost_pass = bool(boot_in and t_in)
        tost_report = {
            "margin": float(tost_margin),
            "bounds": [lo_b, hi_b],
            "ci90_boot": ci90_boot,
            "ci90_cr1_t": ci90_t,
            "equivalent_dual_ci": tost_pass,
            "verdict": (
                "EQUIVALENT_WITHIN_MARGIN"
                if tost_pass
                else "INCONCLUSIVE_INSUFFICIENT_EVIDENCE_FOR_EQUIVALENCE"
            ),
            "power_caveat": "At G=10 conversations, dual-CI TOST within +/-0.05 is structurally underpowered.",
        }

    per_cluster = [
        {
            "cluster_id": keys[i],
            "n_obs": int(ns[i]),
            "mean": float(ybars[i]),
            "dev_from_null": float(devs[i]),
            "direction": "+" if devs[i] > 1e-12 else ("-" if devs[i] < -1e-12 else "0"),
        }
        for i in range(g_eff)
    ]

    return {
        "estimand": estimand_name,
        "null_value": float(null_value),
        "n_obs": int(n_total),
        "g_eff": int(g_eff),
        "pooled_mean": theta_pool,
        "pooled_dev": float(theta_pool - null_value),
        "unweighted_conv_mean": theta_unw,
        "unweighted_conv_dev": float(theta_unw - null_value),
        "median_conv": median_cluster,
        "median_conv_dev": median_dev,
        "hodges_lehmann_dev": hl_dev,
        "directions": {
            "n_positive": n_pos,
            "n_negative": n_neg,
            "n_zero": n_zero,
            "summary": f"{n_pos}/{g_eff} positive, {n_neg}/{g_eff} negative, {n_zero}/{g_eff} zero",
        },
        "sign_flip_primary": {
            "p_two_sided_pooled": p_flip_two_sided,
            "p_two_sided_unweighted": p_flip_unw,
            "min_attainable_p": p_flip_min_possible,
            "null_hypothesis": (
                "H0_sym: The G cluster-level deviations Delta_g are mutually independent "
                "and symmetrically distributed about 0 given cluster sizes n_g "
                "(sign-exchangeability). NOT an unconditional exact test for H0_mean."
            ),
        },
        "cr1_cluster_t": {
            "se": se_cr1,
            "t_stat": float(t_stat),
            "df": int(g_eff - 1) if g_eff >= 2 else 0,
            "p_two_sided": p_t,
            "ci95": ci95_t,
            "ci90": ci90_t,
        },
        "cluster_bootstrap": {
            "boot_reps": boot_reps,
            "ci95": ci95_boot,
            "ci90": ci90_boot,
            "p_two_sided_h0_mean": p_boot_null,
        },
        "wild_cluster_bootstrap_auxiliary": {
            "rademacher": wild_rad,
            "webb6": wild_webb,
        },
        "tost": tost_report,
        "per_cluster": per_cluster,
    }
