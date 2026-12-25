#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B01 graded positive-control pilot (DEV only).

Prevalence levels f: f of streams get the strong target advantage, the rest are
matched. The aggregate mean Delta is approximately f. This is an assay-sensitivity
control, not an H2 test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from ivrc_next.b02_variance import run_variance_pilot  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--fractions", nargs="+", type=float,
                    default=[0.10, 0.20, 0.50, 1.00])
    ap.add_argument("--margin", type=float, default=0.10)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for frac in args.fractions:
        if not 0 < frac <= 1:
            ap.error("fractions must be in (0,1]")
        sub = out / f"pc_{frac:g}"
        s = run_variance_pilot(sub, seed_start=args.seed_start,
                               n_seeds=args.seeds,
                               conditions=["POSITIVE_CONTROL"], pairs=1,
                               margin=args.margin, pc_fraction=frac)
        row = s["by_condition"]["POSITIVE_CONTROL"]
        rows.append({"pc_fraction": frac, "out": str(sub), **row})
    summary = {"status": "dev_graded_positive_control_only",
               "n_seeds": args.seeds, "margin": args.margin,
               "levels": rows,
               "guard": {"dev_only": True,
                         "confirmation_seed_forbidden": True},
               "note": "Prevalence mixture, not a uniform small effect; no H2 verdict."}
    (out / "graded_pc_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
