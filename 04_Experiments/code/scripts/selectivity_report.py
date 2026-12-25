#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B02 skeleton CLI: validate matched inputs and print descriptive selectivity.

This never issues an H2 verdict and never reads historical confirmation logs.
Exit 0 = descriptive report produced; 1 = invalid/missing input.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from ivrc_next.selectivity import compute_selectivity, load_input  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, help="matched_probe_manifest.csv")
    ap.add_argument("--logs", required=True, help="probe_logs.jsonl")
    ap.add_argument("--meta", required=True, help="experiment_meta.json")
    ap.add_argument("--out", default=None, help="optional JSON output")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        data = load_input(args.manifest, args.logs, args.meta)
        report = compute_selectivity(data, n_boot=args.n_boot, seed=args.seed)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "type": type(exc).__name__,
                          "message": str(exc)}, ensure_ascii=False))
        return 1
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
