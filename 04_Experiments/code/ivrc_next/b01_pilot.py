"""B01 acceptance-rate pilot: DEV seeds only, multiple conditions and pairs.

This is a generator-plumbing pilot, not an H2 experiment. It records:
  - requested/success/failed runs;
  - attempts and rejected attempts per run;
  - failed matching-check reasons;
  - balance statistics (distance/degree/weight/path/far) for accepted pairs.

No selectivity/H2 verdict is computed.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .controlled_generator import (CONDITION_ARM, CONDITIONS, GenerationError,
                                   generate_controlled)

FIELDS = ["condition", "arm", "seed", "pairs", "status", "attempts",
          "rejected_attempts", "n_matching", "min_distance", "max_distance",
          "mean_distance", "max_degree_diff", "max_weight_rel_diff",
          "path_equal_all", "far_all", "failed_checks", "error"]


def _success_row(controlled) -> dict:
    checks = [m["checks"] for m in controlled.matchings]
    distances = [m["target"]["distance"] for m in controlled.matchings] + \
                [m["decoy"]["distance"] for m in controlled.matchings]
    degree_diffs = [abs(m["target"]["degree"] - m["decoy"]["degree"])
                    for m in controlled.matchings]
    weight_diffs = []
    for m in controlled.matchings:
        a, b = m["target"]["weight"], m["decoy"]["weight"]
        weight_diffs.append(0.0 if max(a, b) == 0 else abs(a - b) / max(a, b))
    failed = [k for c in checks for k, v in c.items() if not v]
    return {
        "condition": controlled.condition, "arm": controlled.arm,
        "seed": controlled.seed, "pairs": len(controlled.pairs),
        "status": "ok", "attempts": controlled.attempts,
        "rejected_attempts": len(controlled.rejected),
        "n_matching": len(controlled.matchings),
        "min_distance": min(distances), "max_distance": max(distances),
        "mean_distance": float(np.mean(distances)),
        "max_degree_diff": max(degree_diffs),
        "max_weight_rel_diff": max(weight_diffs),
        "path_equal_all": all(c["path_equal"] for c in checks),
        "far_all": all(c["both_far"] for c in checks),
        "failed_checks": ",".join(sorted(set(failed))),
        "error": "",
    }


def _failure_row(condition: str, seed: int, pairs: int, exc: GenerationError) -> dict:
    reasons = []
    for attempt in exc.rejected:
        for group in attempt.get("failed_checks", []):
            reasons.extend(k for k, v in group.items() if not v)
        if "error" in attempt:
            reasons.append(attempt["error"])
    return {
        "condition": condition, "arm": CONDITION_ARM[condition],
        "seed": seed, "pairs": pairs, "status": "failed",
        "attempts": exc.attempts, "rejected_attempts": len(exc.rejected),
        "n_matching": 0, "min_distance": None, "max_distance": None,
        "mean_distance": None, "max_degree_diff": None,
        "max_weight_rel_diff": None, "path_equal_all": False,
        "far_all": False, "failed_checks": ",".join(sorted(set(reasons))),
        "error": str(exc)[:500],
    }


def summarize(rows: list[dict]) -> dict:
    def group(key):
        out = {}
        for row in rows:
            g = out.setdefault(row[key], {"requested": 0, "success": 0,
                                          "failed": 0, "attempts": 0,
                                          "rejected_attempts": 0})
            g["requested"] += 1
            g["success" if row["status"] == "ok" else "failed"] += 1
            g["attempts"] += row["attempts"]
            g["rejected_attempts"] += row["rejected_attempts"]
        for g in out.values():
            g["success_rate"] = g["success"] / g["requested"] if g["requested"] else 0.0
            g["mean_attempts"] = g["attempts"] / g["requested"] if g["requested"] else 0.0
        return out

    ok = [r for r in rows if r["status"] == "ok"]
    rejected_reasons = {}
    for row in rows:
        if row["failed_checks"]:
            for reason in row["failed_checks"].split(","):
                if reason:
                    rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
    return {
        "requested": len(rows),
        "success": len(ok),
        "failed": len(rows) - len(ok),
        "success_rate": len(ok) / len(rows) if rows else 0.0,
        "attempts_total": sum(r["attempts"] for r in rows),
        "mean_attempts": float(np.mean([r["attempts"] for r in rows])) if rows else 0.0,
        "rejected_attempts_total": sum(r["rejected_attempts"] for r in rows),
        "by_condition": group("condition"),
        "by_pairs": group("pairs"),
        "failed_check_counts": rejected_reasons,
        "match_balance": {
            "n_success": len(ok),
            "distance_min": min(r["min_distance"] for r in ok) if ok else None,
            "distance_max": max(r["max_distance"] for r in ok) if ok else None,
            "distance_mean": float(np.mean([r["mean_distance"] for r in ok])) if ok else None,
            "max_degree_diff": max(r["max_degree_diff"] for r in ok) if ok else None,
            "max_weight_rel_diff": max(r["max_weight_rel_diff"] for r in ok) if ok else None,
            "path_equal_rate": float(np.mean([r["path_equal_all"] for r in ok])) if ok else None,
            "far_rate": float(np.mean([r["far_all"] for r in ok])) if ok else None,
        },
        "guard": {"dev_only": True, "confirmation_seed_forbidden": True},
    }


def run_pilot(out_dir: str | Path, *, seed_start: int = 0, n_seeds: int = 50,
              conditions: list[str] | None = None, pairs: list[int] | None = None,
              max_attempts: int = 8) -> dict:
    if seed_start < 0 or n_seeds < 1 or seed_start + n_seeds > 1000:
        raise ValueError("B01 pilot accepts only DEV seeds 0-999")
    conditions = conditions or list(CONDITIONS)
    pairs = pairs or [1]
    if any(c not in CONDITIONS for c in conditions):
        raise ValueError(f"conditions must be in {CONDITIONS}")
    if any(p < 1 or p > 3 for p in pairs):
        raise ValueError("this skeleton supports pairs 1..3")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    rows, failures = [], []
    for condition in conditions:
        arm = CONDITION_ARM[condition]
        for seed in range(seed_start, seed_start + n_seeds):
            for n_pairs in pairs:
                try:
                    controlled = generate_controlled(
                        seed, arm, n_pairs=n_pairs, condition=condition,
                        max_attempts=max_attempts)
                    rows.append(_success_row(controlled))
                except GenerationError as exc:
                    row = _failure_row(condition, seed, n_pairs, exc)
                    rows.append(row)
                    failures.append({"condition": condition, "seed": seed,
                                     "pairs": n_pairs,
                                     "attempts": exc.attempts,
                                     "rejected": exc.rejected})
    fields = list(FIELDS)
    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    summary.update({"seed_start": seed_start, "n_seeds": n_seeds,
                    "conditions": conditions, "pairs": pairs,
                    "max_attempts": max_attempts, "status": "completed"})
    (out / "pilot_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "failed_runs.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "completion.json").write_text(
        json.dumps({"status": "dev_plumbing_only", "runs": len(rows),
                    "summary": "pilot_summary.json"}, ensure_ascii=False,
                   indent=2) + "\n", encoding="utf-8")
    return summary
