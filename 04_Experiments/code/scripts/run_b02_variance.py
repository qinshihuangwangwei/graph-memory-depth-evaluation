#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B02 variance pilot CLI (DEV only): estimate SD(Delta_s), empty/error rates."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from ivrc_next.b02_variance import run_variance_pilot  # noqa: E402
from ivrc_next.controlled_generator import CONDITIONS  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="new/absent output directory")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS,
                    default=["MATCHED"])
    ap.add_argument("--pairs", type=int, default=1)
    ap.add_argument("--max-attempts", type=int, default=8)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--pc-fraction", type=float, default=1.0)
    args = ap.parse_args(argv)
    s = run_variance_pilot(args.out, seed_start=args.seed_start,
                           n_seeds=args.seeds, conditions=args.conditions,
                           pairs=args.pairs, max_attempts=args.max_attempts,
                           margin=args.margin, pc_fraction=args.pc_fraction)
    print(json.dumps({
        "out": str(Path(args.out)), "status": s["status"],
        "seed_start": s["seed_start"], "n_seeds": s["n_seeds"],
        "conditions": s["conditions"], "pairs": s["pairs"],
        "by_condition": s["by_condition"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
