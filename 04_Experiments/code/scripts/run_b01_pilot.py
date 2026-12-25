#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B01 skeleton pilot runner: DEV seeds only, new output directory, no overwrite.

This writes raw controlled streams + matching reports for B02 plumbing checks.
It is not a confirmation run and does not write into implementation_2026-11-27/runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from ivrc_next.controlled_generator import ARMS, generate_controlled  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="new/absent output directory")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=["TMS"])
    ap.add_argument("--pairs", type=int, default=1, help="matched pairs per stream")
    args = ap.parse_args(argv)
    if args.streams < 1 or args.seed0 < 0 or args.seed0 + args.streams > 1000:
        ap.error("B01 skeleton accepts only DEV seeds 0-999")
    if args.pairs < 1:
        ap.error("--pairs must be >= 1")
    if len(set(args.arms)) != len(args.arms):
        ap.error("duplicate arm")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    try:
        for arm in args.arms:
            for seed in range(args.seed0, args.seed0 + args.streams):
                result = generate_controlled(seed, arm, n_pairs=args.pairs)
                name = f"{arm}_{seed}"
                raw = result.as_raw()
                (out / f"{name}_stream.json").write_text(
                    json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
                (out / f"{name}_matching.json").write_text(
                    json.dumps(result.matchings, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
                records.append({"arm": arm, "seed": seed, "status": "ok"})
        (out / "completion.json").write_text(
            json.dumps({"status": "dev_plumbing_only", "records": records},
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except BaseException as exc:  # noqa: BLE001
        (out / "aborted.json").write_text(
            json.dumps({"status": "aborted", "type": type(exc).__name__,
                        "message": str(exc), "records": records},
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise
    print(json.dumps({"out": str(out), "status": "dev_plumbing_only",
                      "streams": len(records)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
