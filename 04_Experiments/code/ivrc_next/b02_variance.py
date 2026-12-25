"""B02 variance pilot: DEV-only estimation of SD(Δ_s), empty/error rates.

This is a design-only pilot. It does NOT test H2, does NOT use confirmation
seeds, and does NOT freeze δ or N.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import tempfile
from pathlib import Path

from .b01_adapter import export_b02_inputs
from .controlled_generator import (CONDITION_ARM, CONDITIONS, GenerationError,
                                   generate_controlled)
from .selectivity import compute_selectivity, load_input

FIELDS = ["condition", "arm", "seed", "pairs", "generation_status",
          "n_streams", "n_delta", "delta_mean", "delta_sd",
          "empty_probe_count", "missing_count", "error"]


def summarize_deltas(values: list[float], *, empty_probes: int = 0,
                     missing: int = 0) -> dict:
    if not values:
        return {"n": 0, "mean": None, "sd": None, "median": None,
                "min": None, "max": None, "empty_probes": empty_probes,
                "missing": missing}
    return {
        "n": len(values),
        "mean": float(statistics.fmean(values)),
        "sd": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "median": float(statistics.median(values)),
        "min": min(values), "max": max(values),
        "empty_probes": empty_probes, "missing": missing,
    }


def power_n(sd: float, delta_alt: float, *, margin: float = 0.10,
            alpha: float = 0.05, power: float = 0.90) -> int:
    if sd <= 0 or delta_alt <= margin:
        raise ValueError("require sd>0 and delta_alt>margin")
    z_alpha = statistics.NormalDist().inv_cdf(1 - alpha)
    z_power = statistics.NormalDist().inv_cdf(power)
    return int(math.ceil(((z_alpha + z_power) * sd / (delta_alt - margin)) ** 2))


def run_variance_pilot(out_dir: str | Path, *, seed_start: int = 0,
                       n_seeds: int = 100, conditions: list[str] | None = None,
                       pairs: int = 1, max_attempts: int = 8,
                       margin: float = 0.10, pc_fraction: float = 1.0) -> dict:
    if seed_start < 0 or n_seeds < 1 or seed_start + n_seeds > 1000:
        raise ValueError("B02 variance pilot accepts only DEV seeds 0-999")
    conditions = conditions or ["MATCHED"]
    if any(c not in CONDITIONS for c in conditions):
        raise ValueError(f"conditions must be in {CONDITIONS}")
    if pairs < 1 or pairs > 3:
        raise ValueError("this skeleton supports pairs 1..3")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    delta_rows = []
    for condition in conditions:
        arm = CONDITION_ARM[condition]
        for seed in range(seed_start, seed_start + n_seeds):
            try:
                controlled = generate_controlled(seed, arm, n_pairs=pairs,
                                                 condition=condition,
                                                 max_attempts=max_attempts,
                                                 pc_fraction=pc_fraction)
            except GenerationError as exc:
                rows.append({"condition": condition, "arm": arm, "seed": seed,
                             "pairs": pairs, "generation_status": "failed",
                             "n_streams": 0, "n_delta": 0, "delta_mean": None,
                             "delta_sd": None, "empty_probe_count": 0,
                             "missing_count": 0, "error": str(exc)[:300]})
                continue
            with tempfile.TemporaryDirectory(prefix="b02var_") as tmp:
                exported = export_b02_inputs(
                    controlled, Path(tmp) / "export",
                    evidence_id=f"B02VAR-{condition}-{seed}",
                    far_frac=0.7, k=5)
                data = load_input(exported["manifest"], exported["logs"],
                                  exported["meta"])
                report = compute_selectivity(data, n_boot=200, seed=0)
            deltas = [float(v) for v in report["stream_deltas"].values()]
            for sid, value in report["stream_deltas"].items():
                delta_rows.append({"condition": condition, "seed": seed,
                                   "stream_id": sid, "delta": value,
                                   "probe_t": next(p["probe_t"] for p in report["per_probe"][sid])})
            rows.append({
                "condition": condition, "arm": arm, "seed": seed, "pairs": pairs,
                "generation_status": "ok", "n_streams": report["n_streams"],
                "n_delta": len(deltas),
                "delta_mean": float(statistics.fmean(deltas)) if deltas else None,
                "delta_sd": float(statistics.stdev(deltas)) if len(deltas) > 1 else 0.0,
                "empty_probe_count": report["n_empty_output_probes"],
                "missing_count": len(report["missing"]), "error": "",
            })
    with (out / "variance_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with (out / "deltas.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "seed", "stream_id",
                                          "delta", "probe_t"])
        w.writeheader()
        w.writerows(delta_rows)
    by_condition = {}
    for condition in conditions:
        rs = [r for r in rows if r["condition"] == condition]
        ok = [r for r in rs if r["generation_status"] == "ok"]
        ds = [float(d["delta"]) for d in delta_rows if d["condition"] == condition]
        s = summarize_deltas(ds, empty_probes=sum(r["empty_probe_count"] for r in ok),
                             missing=sum(r["missing_count"] for r in ok))
        s.update({"requested": len(rs), "generation_success": len(ok),
                  "generation_failed": len(rs) - len(ok),
                  "generation_failure_rate": (len(rs) - len(ok)) / len(rs) if rs else 0.0,
                  "empty_probe_rate": (s["empty_probes"] /
                                       max(1, sum(r["n_streams"] for r in ok))
                                       if ok else 0.0)})
        if s["sd"] and s["sd"] > 0:
            s["power_n"] = {
                "margin": margin,
                "delta_alt_0.20": power_n(s["sd"], 0.20, margin=margin),
                "delta_alt_0.30": power_n(s["sd"], 0.30, margin=margin),
            }
        else:
            s["power_n"] = None
        by_condition[condition] = s
    summary = {
        "status": "dev_variance_pilot_only",
        "seed_start": seed_start, "n_seeds": n_seeds,
        "conditions": conditions, "pairs": pairs, "max_attempts": max_attempts,
        "margin_candidate": margin, "pc_fraction": pc_fraction,
        "by_condition": by_condition,
        "guard": {"dev_only": True, "confirmation_seed_forbidden": True},
        "note": "Descriptive variance only; no H2 verdict; delta/N not frozen.",
    }
    (out / "variance_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "completion.json").write_text(
        json.dumps({"status": "dev_variance_pilot_only", "runs": len(rows),
                    "deltas": len(delta_rows)}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return summary
