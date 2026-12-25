#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_dev_scoring.py — dev comparison of spreading-activation scoring rules.

Variants:
  sum                    : paper formula (sum over paths/hops)
  max_nopenalty (eta=1)  : max-over-paths, no intermediate penalty
  max_eta_0.9/0.7/0.5/0.3: max-over-paths + eta^{#intermediates}

Question: does max-over-paths + intermediate penalty turn the κ dose-response
positive (higher κ -> higher FarRec@k)?  DEV SEEDS ONLY.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ivrc.config import GenConfig, MechConfig  # noqa: E402
from ivrc.generator import make_stream  # noqa: E402
from ivrc.mechanism import (  # noqa: E402
    activity_trace, build_graph, derive_diffusion_params, diffusion,
    diffusion_maxpath, last_occurrence,
)
from ivrc.metrics import aggregate_over_streams, evaluate  # noqa: E402
from ivrc.stats import paired_bootstrap_diff  # noqa: E402

CONDITIONS = ["K025", "K050", "K075", "SIGNAL+"]
KAPPA = {"K025": 0.25, "K050": 0.5, "K075": 0.75, "SIGNAL+": 1.0}


def topk_from_scores(scores, items, t, trace, h_ref, k):
    last = last_occurrence(items[:t], t)
    cand = []
    for tok, sc in scores.items():
        if tok in trace or sc <= 0:
            continue
        gap = t - 1 - last.get(tok, -10 ** 9)
        if gap < h_ref:
            continue
        cand.append((tok, sc))
    cand.sort(key=lambda x: -x[1])
    return cand[:k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--T", type=int, default=600)
    ap.add_argument("--events", type=int, default=48)
    ap.add_argument("--clusters", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "dev_scoring.json"))
    args = ap.parse_args()

    variants = {
        "sum": lambda adj, tr, L, lam, dbar: diffusion(adj, tr, L, lam, dbar),
        "max_nopenalty": lambda adj, tr, L, lam, dbar: diffusion_maxpath(
            adj, tr, L, lam, dbar, eta=1.0),
        "max_eta0.9": lambda adj, tr, L, lam, dbar: diffusion_maxpath(
            adj, tr, L, lam, dbar, eta=0.9),
        "max_eta0.7": lambda adj, tr, L, lam, dbar: diffusion_maxpath(
            adj, tr, L, lam, dbar, eta=0.7),
        "max_eta0.5": lambda adj, tr, L, lam, dbar: diffusion_maxpath(
            adj, tr, L, lam, dbar, eta=0.5),
        "max_eta0.3": lambda adj, tr, L, lam, dbar: diffusion_maxpath(
            adj, tr, L, lam, dbar, eta=0.3),
    }
    seeds = list(range(args.seed0, args.seed0 + args.streams))
    mech = MechConfig(window=10, h=50, h_ref=20, k=5, L=3, target_mu=1.5,
                      null_B=0, activation="always")
    t0 = time.time()
    results: dict = {"config": vars(args), "seeds": seeds,
                     "variants": {v: {} for v in variants},
                     "far_rec": {v: {} for v in variants}}
    for cond in CONDITIONS:
        per_variant = {v: [] for v in variants}
        for seed in seeds:
            gen = GenConfig(T=args.T, n_events=args.events,
                            n_clusters=args.clusters, seed=seed)
            stream = make_stream(gen, cond, seed)
            outputs = {v: {} for v in variants}
            for p in stream.probes:
                t = p.t
                g = build_graph(stream.items[:t], mech.window, mech.gamma)
                tr = activity_trace(stream.items[:t], t, mech.h, mech.beta)
                L, lam = derive_diffusion_params(g, mech)
                for name, fn in variants.items():
                    sc = fn(g.adj, tr, L, lam, g.dbar)
                    outputs[name][t] = topk_from_scores(
                        sc, stream.items, t, tr, mech.h_ref, mech.k)
            for name in variants:
                per_variant[name].append(
                    evaluate(stream, outputs[name], k=mech.k, far_frac=0.7))
        for name in variants:
            agg = aggregate_over_streams(per_variant[name]).summary()
            results["variants"][name][cond] = agg
            results["far_rec"][name][cond] = agg["far_rec@k"]
    results["elapsed_sec"] = round(time.time() - t0, 1)

    # trends and paired tests
    trends = {}
    for name in variants:
        xs = np.array([KAPPA[c] for c in CONDITIONS], dtype=float)
        ys = np.array([results["far_rec"][name][c] for c in CONDITIONS])
        trends[name] = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 1 else float("nan")
    results["kappa_trend_r"] = trends
    paired = {}
    for name in variants:
        v75 = np.array([results["variants"][name]["K075"][k] for k in []])
        # per-stream values: recompute from stored aggregates is not enough; use summary only
    # paired test needs per-stream values -> recompute quickly from stored per-stream? store them
    # (kept simple: rerun is cheap; store per-stream far_rec in results above if needed later)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Dev scoring comparison (always-on activation)\n",
             f"- dev seeds {seeds[0]}–{seeds[-1]} ({len(seeds)} streams/condition)",
             f"- T={args.T}, events={args.events}, clusters={args.clusters}, k=5",
             f"- elapsed {results['elapsed_sec']} s\n",
             "| variant | " + " | ".join(CONDITIONS) + " | r(κ, FarRec) |",
             "|---" * (len(CONDITIONS) + 2) + "|"]
    for name in variants:
        row = [f"{results['far_rec'][name][c]:.3f}" for c in CONDITIONS]
        lines.append(f"| {name} | " + " | ".join(row) + f" | {trends[name]:+.3f} |")
    lines.append("\n目标：r(κ, FarRec) 由负转正，且 SIGNAL+ > K075 > K050 > K025。")
    report = out.with_suffix(".md")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out} and {report}")


if __name__ == "__main__":
    main()
