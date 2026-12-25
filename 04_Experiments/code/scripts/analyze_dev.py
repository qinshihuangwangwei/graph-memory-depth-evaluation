#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""analyze_dev.py — dev analysis template for the preregistered plan.

Reads dev outputs (outputs/dev_trigger_c.json), reconstructs per-stream metrics,
and produces:
  * H1: quadratic fit of FarRec@5 against kappa, peak location, bootstrap CI of
    the peak, F-test quadratic vs linear;
  * H2: TOST equivalence test of decoy precision against the base rate
    (margin 0.10);
  * secondary paired comparisons with Holm and BH correction;
  * P1 leakage check (NULL condition vs base rate).

DEV SEEDS ONLY. This is the template for the confirmatory analysis; it must be
frozen with a commit hash before the test seeds are touched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ivrc.config import GenConfig  # noqa: E402
from ivrc.generator import make_stream  # noqa: E402
from ivrc.stats import (  # noqa: E402
    benjamini_hochberg, bootstrap_ci, holm, paired_bootstrap_diff,
    quadratic_peak,
)

KAPPA = {"NULL": 0.0, "K025": 0.25, "K050": 0.5, "K075": 0.75, "SIGNAL+": 1.0}


def base_rate_for(condition: str, seed: int, T: int, events: int,
                  clusters: int, far_frac: float = 0.7) -> float:
    """Mean base rate over probes: |far targets| / number of distinct seen items.

    The comparison must be made against the probability that a random candidate
    is a *far* target, because FarRec@5 only counts far targets.
    """
    cfg = GenConfig(T=T, n_events=events, n_clusters=clusters, seed=seed)
    stream = make_stream(cfg, condition, seed)
    tau = far_frac * stream.T
    vals = []
    probes = list(stream.probes) + list(stream.decoy_probes)
    for p in probes:
        last: dict[int, int] = {}
        for i in range(p.t):
            last[int(stream.items[i])] = i
        n_far = sum(1 for a in p.targets
                    if a in last and p.t - 1 - last[a] > tau)
        seen = len({int(x) for x in stream.items[:p.t]})
        if seen:
            vals.append(n_far / seen)
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "outputs" / "dev_trigger_c.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "dev_analysis.md"))
    ap.add_argument("--B", type=int, default=10000)
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    seeds = data["seeds"]
    n = len(seeds)
    cfgd = data["config"]
    T, events, clusters = cfgd["T"], cfgd["events"], cfgd["clusters"]

    def arr(cond: str, meth: str = "mechanism", metric: str = "far_rec@k") -> np.ndarray:
        return np.array([r[metric] for r in data["conditions"][cond][meth]],
                        dtype=float)

    lines = ["# Dev analysis — preregistered-template run (DEV SEEDS ONLY)\n",
             f"- streams/condition: {n}; seeds {seeds[0]}–{seeds[-1]}",
             f"- T={T}, events={events}, clusters={clusters}, k=5\n"]

    # ---------------- H1: inverted-U ----------------
    conds = ["NULL", "K025", "K050", "K075", "SIGNAL+"]
    means = np.array([np.nanmean(arr(c)) for c in conds])
    ks = np.array([KAPPA[c] for c in conds])
    fit = quadratic_peak(ks, means)

    # bootstrap over streams: peak and beta2
    rng = np.random.default_rng(0)
    peaks, betas = [], []
    for _ in range(args.B):
        idx = rng.integers(0, n, n)
        m = np.array([np.nanmean(arr(c)[idx]) for c in conds])
        f = quadratic_peak(ks, m)
        if "error" in f:
            continue
        betas.append(f["beta2"])
        if f["curvature_negative"]:
            peaks.append(f["peak"])
    peaks = np.array(peaks)
    peak_lo, peak_hi = (np.percentile(peaks, [2.5, 97.5]) if len(peaks) > 20
                        else (float("nan"), float("nan")))

    # per-stream quadratic -> peak distribution (paired over conditions)
    per_stream_peaks = []
    for i in range(n):
        m = np.array([arr(c)[i] for c in conds])
        f = quadratic_peak(ks, m)
        if "error" not in f and f["curvature_negative"]:
            per_stream_peaks.append(f["peak"])
    per_stream_peaks = np.array(per_stream_peaks)

    # F-test quadratic vs linear on the 5 condition means
    Xq = np.column_stack([ks ** 2, ks, np.ones_like(ks)])
    Xl = np.column_stack([ks, np.ones_like(ks)])
    bq, *_ = np.linalg.lstsq(Xq, means, rcond=None)
    bl, *_ = np.linalg.lstsq(Xl, means, rcond=None)
    sse_q = float(np.sum((means - Xq @ bq) ** 2))
    sse_l = float(np.sum((means - Xl @ bl) ** 2))
    df1, df2 = 1, len(means) - 3
    F = ((sse_l - sse_q) / df1) / (sse_q / df2) if sse_q > 0 and df2 > 0 else float("nan")

    lines.append("## H1: inverted-U (FarRec@5 vs kappa)\n")
    lines.append("| kappa | mean FarRec@5 |")
    lines.append("|---|---|")
    for c, m in zip(conds, means):
        lines.append(f"| {KAPPA[c]:.2f} | {m:.3f} |")
    lines.append("")
    lines.append(f"- quadratic: beta2={fit.get('beta2', float('nan')):+.4f}, "
                 f"beta1={fit.get('beta1', float('nan')):+.4f}, "
                 f"peak={fit.get('peak', float('nan')):.3f}, R2={fit.get('r2', float('nan')):.3f}")
    lines.append(f"- F(quad vs linear) = {F:.2f} (df1={df1}, df2={df2})")
    lines.append(f"- bootstrap peak 95% CI: [{peak_lo:.3f}, {peak_hi:.3f}] "
                 f"({len(peaks)}/{args.B} replicates with beta2<0)")
    lines.append(f"- per-stream peak median [{np.percentile(per_stream_peaks, 50):.3f}] "
                 f"95% CI [{np.percentile(per_stream_peaks, 2.5):.3f}, "
                 f"{np.percentile(per_stream_peaks, 97.5):.3f}] "
                 f"({len(per_stream_peaks)}/{n} streams with beta2<0)")
    lines.append("")
    lines.append(f"**H1 verdict**: peak in [0.4,0.7]? "
                 f"{'yes' if 0.4 <= fit.get('peak', -1) <= 0.7 else 'no'}; "
                 f"beta2<0? {'yes' if fit.get('curvature_negative') else 'no'}; "
                 f"95% CI [{peak_lo:.3f},{peak_hi:.3f}] (reported, not required to lie inside)\n")

    # ---------------- P1: leakage (NULL vs base rate) ----------------
    null_far = arr("NULL")[np.isfinite(arr("NULL"))]
    base_null = np.array([base_rate_for("NULL", s, T, events, clusters) for s in seeds])
    lines.append("## P1: leakage check (NULL condition)\n")
    lines.append(f"- mechanism FarRec@5 at NULL: {null_far.mean():.4f} (± {null_far.std(ddof=1)/np.sqrt(len(null_far)):.4f} SE)")
    lines.append(f"- base rate (NULL probes): {base_null.mean():.4f}")
    lines.append(f"- difference: {null_far.mean() - base_null.mean():+.4f} "
                 f"(|diff| < 0.05? {'yes' if abs(null_far.mean() - base_null.mean()) < 0.05 else 'NO'})\n")

    # ---------------- H2: decoy TOST ----------------
    dec = arr("DECOY", "mechanism", "decoy_prec")
    base_dec = np.array([base_rate_for("DECOY", s, T, events, clusters) for s in seeds])
    diff = dec - base_dec
    rng2 = np.random.default_rng(1)
    boot = np.array([np.nanmean(diff[rng2.integers(0, n, n)]) for _ in range(args.B)])
    rng3 = np.random.default_rng(2)
    boot2 = np.array([np.nanmean(diff[rng3.integers(0, n, n)]) for _ in range(args.B)])
    margin = 0.10
    p_low = float(np.mean(boot2 <= -margin))
    p_high = float(np.mean(boot2 >= margin))
    tost_p = max(p_low, p_high)
    ci90 = np.percentile(boot2, [5, 95])
    lines.append("## H2: decoy precision vs base rate (TOST, margin 0.10)\n")
    lines.append(f"- decoy precision: {np.nanmean(dec):.4f}; base rate: {base_dec.mean():.4f}; "
                 f"mean difference: {np.nanmean(diff):+.4f}")
    lines.append(f"- 90% bootstrap CI of difference: [{ci90[0]:+.4f}, {ci90[1]:+.4f}]")
    lines.append(f"- TOST p = {tost_p:.4f} (lower {p_low:.4f}, upper {p_high:.4f}); "
                 f"equivalence at 0.05? {'yes' if tost_p < 0.05 and ci90[0] > -margin and ci90[1] < margin else 'no'}\n")

    # ---------------- secondary comparisons ----------------
    comparisons = {
        "mechanism vs PPR @ SIGNAL+": (arr("SIGNAL+", "mechanism"), arr("SIGNAL+", "ppr")),
        "mechanism vs one-hop @ SIGNAL+": (arr("SIGNAL+", "mechanism"), arr("SIGNAL+", "one_hop")),
        "mechanism vs PPMI-SVD @ SIGNAL+": (arr("SIGNAL+", "mechanism"), arr("SIGNAL+", "ppmi_svd")),
        "mechanism SIGNAL+ vs NULL": (arr("SIGNAL+", "mechanism"), arr("NULL", "mechanism")),
        "mechanism K075 vs K025": (arr("K075", "mechanism"), arr("K025", "mechanism")),
    }
    raw_p, rows = [], []
    for name, (a, b) in comparisons.items():
        d = paired_bootstrap_diff(a, b, B=5000, seed=0)
        raw_p.append(d.get("p_two_sided", float("nan")))
        rows.append((name, d))
    holm_p = holm(raw_p)
    bh_p = benjamini_hochberg(raw_p)
    lines.append("## Secondary comparisons (paired bootstrap; Holm + BH)\n")
    lines.append("| comparison | mean diff | 95% CI | p_boot | p_Holm | p_BH |")
    lines.append("|---|---|---|---|---|---|")
    for (name, d), ph, pb in zip(rows, holm_p, bh_p):
        lines.append(f"| {name} | {d.get('mean_diff', float('nan')):+.3f} | "
                     f"[{d.get('ci_low', float('nan')):+.3f}, {d.get('ci_high', float('nan')):+.3f}] | "
                     f"{d.get('p_two_sided', float('nan')):.4f} | {ph:.4f} | {pb:.4f} |")
    lines.append("")

    report = "\n".join(lines)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
