#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_dev_trigger_c.py — Scheme C dev validation: always-on activation.

Question: without a statistical trigger gate (the mechanism reports top-k
activations at every step), does the co-occurrence mechanism show a monotone κ
signal on FarRec@k, and does it beat information-matched baselines?

This is a DEV-SEED experiment (seeds 0-999). It is NOT a confirmatory run and
must not be reported as a paper result.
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

from ivrc.config import Config, GenConfig, MechConfig  # noqa: E402
from ivrc.evaluation import run_stream  # noqa: E402
from ivrc.generator import make_stream  # noqa: E402
from ivrc.stats import paired_bootstrap_diff, holm  # noqa: E402

METHODS = ("mechanism", "recency", "frequency", "one_hop", "random",
           "bm25", "ppr", "ppmi_svd", "oracle")
KAPPAS = {"K025": 0.25, "K050": 0.5, "K075": 0.75, "SIGNAL+": 1.0}


def build_config(condition: str, seed: int, T: int, n_events: int,
                 n_clusters: int) -> Config:
    gen = GenConfig(T=T, n_events=n_events, n_clusters=n_clusters, seed=seed)
    mech = MechConfig(window=10, h=50, h_ref=20, k=5, L=3, target_mu=1.5,
                      null_B=0, activation="always")
    return Config(gen=gen, mech=mech, condition=condition)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--T", type=int, default=600)
    ap.add_argument("--events", type=int, default=48)
    ap.add_argument("--clusters", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "dev_trigger_c.json"))
    args = ap.parse_args()

    conditions = ["NULL", "K025", "K050", "K075", "SIGNAL+", "DECOY"]
    seeds = list(range(args.seed0, args.seed0 + args.streams))
    t0 = time.time()
    data: dict = {"config": vars(args), "conditions": {}, "seeds": seeds}

    for cond in conditions:
        data["conditions"][cond] = {m: [] for m in METHODS}
        for seed in seeds:
            cfg = build_config(cond, seed, args.T, args.events, args.clusters)
            stream = make_stream(cfg.gen, cond, seed)
            res = run_stream(stream, cfg.mech, seed=seed, methods=METHODS)
            for m in METHODS:
                s = res["aggregates"][m].summary()
                data["conditions"][cond][m].append({
                    "far_rec@k": s["far_rec@k"],
                    "rec@k": s["rec@k"],
                    "far_prec": s["far_prec"],
                    "decoy_prec": s["decoy_prec"],
                    "n_probes": s["n_probes"],
                })

    # ---------------- analysis ----------------
    def vals(cond: str, meth: str, metric: str = "far_rec@k") -> np.ndarray:
        return np.array([r[metric] for r in data["conditions"][cond][meth]],
                        dtype=float)

    def mean(cond: str, meth: str, metric: str = "far_rec@k") -> float:
        v = vals(cond, meth, metric)
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) else float("nan")

    summary = {
        "n_streams": len(seeds),
        "elapsed_sec": None,
        "far_rec_means": {},
        "paired_tests": {},
        "kappa_trend": {},
        "decoy": {},
    }
    for cond in conditions:
        summary["far_rec_means"][cond] = {m: mean(cond, m) for m in METHODS}

    def paired(a: str, b: str, meth: str = "mechanism") -> dict:
        va, vb = vals(a, meth), vals(b, meth)
        ok = np.isfinite(va) & np.isfinite(vb)
        if ok.sum() < 2:
            return {"n": int(ok.sum()), "error": "too few finite pairs"}
        d = paired_bootstrap_diff(va[ok], vb[ok], B=5000, seed=0)
        d["n"] = int(ok.sum())
        return d

    summary["paired_tests"]["SIGNAL+_vs_NULL"] = paired("SIGNAL+", "NULL")
    summary["paired_tests"]["K075_vs_K025"] = paired("K075", "K025")
    summary["paired_tests"]["mechanism_vs_PPR_SIGNAL+"] = paired(
        "SIGNAL+", "SIGNAL+", meth="mechanism")
    summary["paired_tests"]["mechanism_vs_PPR_SIGNAL+"] = paired_bootstrap_diff(
        vals("SIGNAL+", "mechanism"), vals("SIGNAL+", "ppr"), B=5000, seed=0)
    summary["paired_tests"]["mechanism_vs_onehop_SIGNAL+"] = paired_bootstrap_diff(
        vals("SIGNAL+", "mechanism"), vals("SIGNAL+", "one_hop"), B=5000, seed=0)

    ks = np.array([KAPPAS[c] for c in KAPPAS])
    mech_means = np.array([mean(c, "mechanism") for c in KAPPAS])
    summary["kappa_trend"] = {
        "kappas": ks.tolist(),
        "mechanism_far_rec": mech_means.tolist(),
        "pearson_r": float(np.corrcoef(ks, mech_means)[0, 1]) if len(ks) > 1 else float("nan"),
    }

    summary["decoy"] = {
        "mechanism_decoy_prec": mean("DECOY", "mechanism", "decoy_prec"),
        "ppr_decoy_prec": mean("DECOY", "ppr", "decoy_prec"),
        "oracle_decoy_prec": mean("DECOY", "oracle", "decoy_prec"),
    }
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    data["summary"] = summary

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- console + markdown report ----------------
    lines = []
    lines.append("# Scheme C dev validation (always-on activation)\n")
    lines.append(f"- dev seeds: {seeds[0]}–{seeds[-1]} ({len(seeds)} streams/condition)")
    lines.append(f"- T={args.T}, events={args.events}, clusters={args.clusters}, k=5")
    lines.append(f"- elapsed: {summary['elapsed_sec']} s\n")
    lines.append("## FarRec@k by condition (mean over streams)\n")
    header = "| method | " + " | ".join(conditions) + " |"
    lines.append(header)
    lines.append("|---" * (len(conditions) + 1) + "|")
    for m in METHODS:
        row = [f"{summary['far_rec_means'][c][m]:.3f}" for c in conditions]
        lines.append(f"| {m} | " + " | ".join(row) + " |")
    lines.append("\n## Paired bootstrap (mechanism)\n")
    for name, d in summary["paired_tests"].items():
        lines.append(f"- **{name}**: mean_diff={d.get('mean_diff', float('nan')):.3f}, "
                     f"95% CI [{d.get('ci_low', float('nan')):.3f}, {d.get('ci_high', float('nan')):.3f}], "
                     f"p_boot={d.get('p_two_sided', float('nan')):.3f}, n={d.get('n', 0)}")
    lines.append("\n## κ trend (mechanism, FarRec@k)\n")
    for c, v in zip(KAPPAS, summary["kappa_trend"]["mechanism_far_rec"]):
        lines.append(f"- {c}: {v:.3f}")
    lines.append(f"- Pearson r(κ, FarRec) = {summary['kappa_trend']['pearson_r']:.3f}")
    lines.append("\n## Decoy condition\n")
    lines.append(f"- mechanism decoy_prec = {summary['decoy']['mechanism_decoy_prec']:.3f}")
    lines.append(f"- PPR decoy_prec = {summary['decoy']['ppr_decoy_prec']:.3f}")
    lines.append(f"- oracle decoy_prec = {summary['decoy']['oracle_decoy_prec']:.3f}")

    report_path = out.with_suffix(".md")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out} and {report_path}")


if __name__ == "__main__":
    main()
