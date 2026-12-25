#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B01 -> B02 plumbing: generate a DEV controlled stream, export matched
manifest/logs, and print descriptive selectivity. No H2 verdict.

Example:
  python code/scripts/b01_to_b02.py --seed 7 --arm TMS --pairs 2 --out /tmp/b01_b02
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from ivrc_next.b01_adapter import export_b02_inputs  # noqa: E402
from ivrc_next.controlled_generator import ARMS, generate_controlled  # noqa: E402
from ivrc_next.selectivity import compute_selectivity, load_input  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--arm", choices=ARMS, default="TMS")
    ap.add_argument("--pairs", type=int, default=1)
    ap.add_argument("--out", required=True, help="new/absent output directory")
    ap.add_argument("--evidence-id", default=None)
    ap.add_argument("--far-frac", type=float, default=0.7)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    out = Path(args.out)
    controlled = generate_controlled(args.seed, args.arm, n_pairs=args.pairs)
    evidence = args.evidence_id or f"B01-DEV-{args.seed}-{args.arm}"
    exported = export_b02_inputs(controlled, out, evidence_id=evidence,
                                 far_frac=args.far_frac)
    data = load_input(exported["manifest"], exported["logs"], exported["meta"])
    report = compute_selectivity(data, n_boot=args.n_boot, seed=0)
    (out / "selectivity_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "out": str(out), "n_streams": report["n_streams"],
        "mean_delta": report["mean_delta"],
        "bootstrap_95ci": report["bootstrap_95ci"],
        "H2_verdict": report["H2_verdict"],
        "status": report["status"],
        "missing": len(report["missing"]),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
