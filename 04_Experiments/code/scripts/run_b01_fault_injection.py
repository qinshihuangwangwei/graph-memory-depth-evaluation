#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B01 fault-injection audit: deliberately break matching and verify the
generator rejects each stream with the expected failed check.

DEV seeds only. This audits detection/classification, not H2 or real acceptance.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from ivrc_next.controlled_generator import GenerationError, generate_controlled  # noqa: E402

FAULTS = {
    "distance": "distance_within_tol",
    "degree": "degree_within_tol",
    "weight": "weight_close",
    "not_far": "both_far",
}
FIELDS = ["fault", "seed", "detected", "expected_check", "observed_failed",
          "attempts", "rejected_attempts", "error"]


def _failed_checks(exc: GenerationError) -> set[str]:
    out = set()
    for attempt in exc.rejected:
        for checks in attempt.get("failed_checks", []):
            out.update(k for k, v in checks.items() if not v)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--max-attempts", type=int, default=2)
    args = ap.parse_args(argv)
    if args.seed_start < 0 or args.seeds < 1 or args.seed_start + args.seeds > 1000:
        ap.error("B01 fault audit accepts only DEV seeds 0-999")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    baseline_ok = 0
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        baseline = generate_controlled(seed, "TMS", max_attempts=8)
        if baseline.matching["passed"]:
            baseline_ok += 1
        for fault, expected in FAULTS.items():
            try:
                generate_controlled(seed, "TMS", fault_mode=fault,
                                    max_attempts=args.max_attempts)
                rows.append({"fault": fault, "seed": seed, "detected": False,
                             "expected_check": expected, "observed_failed": "",
                             "attempts": args.max_attempts, "rejected_attempts": 0,
                             "error": "fault was NOT detected"})
            except GenerationError as exc:
                failed = sorted(_failed_checks(exc))
                rows.append({"fault": fault, "seed": seed,
                             "detected": expected in failed,
                             "expected_check": expected,
                             "observed_failed": ",".join(failed),
                             "attempts": exc.attempts,
                             "rejected_attempts": len(exc.rejected),
                             "error": ""})
    with (out / "fault_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    by_fault = {}
    for fault, expected in FAULTS.items():
        rs = [r for r in rows if r["fault"] == fault]
        detected = [r for r in rs if r["detected"]]
        observed = {}
        for r in rs:
            for reason in r["observed_failed"].split(","):
                if reason:
                    observed[reason] = observed.get(reason, 0) + 1
        by_fault[fault] = {
            "requested": len(rs), "detected": len(detected),
            "undetected": len(rs) - len(detected),
            "detection_rate": len(detected) / len(rs) if rs else 0.0,
            "expected_check": expected,
            "expected_check_rate": sum(expected in r["observed_failed"].split(",")
                                       for r in rs) / len(rs) if rs else 0.0,
            "observed_failed_check_counts": observed,
        }
    summary = {"status": "dev_fault_audit_only",
               "seed_start": args.seed_start, "n_seeds": args.seeds,
               "max_attempts": args.max_attempts,
               "baseline": {"requested": args.seeds, "success": baseline_ok,
                            "success_rate": baseline_ok / args.seeds},
               "by_fault": by_fault,
               "guard": {"dev_only": True, "confirmation_seed_forbidden": True}}
    (out / "fault_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "completion.json").write_text(
        json.dumps({"status": "dev_fault_audit_only", "runs": len(rows)},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
