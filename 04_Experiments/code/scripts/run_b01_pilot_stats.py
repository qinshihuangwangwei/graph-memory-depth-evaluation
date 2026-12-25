#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the B01 acceptance-rate / multi-condition DEV pilot.

This is not a confirmation experiment and does not compute H2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from ivrc_next.b01_pilot import run_pilot  # noqa: E402
from ivrc_next.controlled_generator import CONDITIONS  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="new/absent output directory")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    ap.add_argument("--pairs", nargs="+", type=int, default=[1])
    ap.add_argument("--max-attempts", type=int, default=8)
    args = ap.parse_args(argv)
    summary = run_pilot(args.out, seed_start=args.seed_start, n_seeds=args.seeds,
                        conditions=args.conditions, pairs=args.pairs,
                        max_attempts=args.max_attempts)
    print(json.dumps({
        "out": str(Path(args.out)),
        "requested": summary["requested"],
        "success": summary["success"],
        "failed": summary["failed"],
        "success_rate": summary["success_rate"],
        "mean_attempts": summary["mean_attempts"],
        "rejected_attempts_total": summary["rejected_attempts_total"],
        "by_condition": summary["by_condition"],
        "by_pairs": summary["by_pairs"],
        "failed_check_counts": summary["failed_check_counts"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
