#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_smoke.py — fast end-to-end smoke run on development seeds.

This is NOT the confirmatory experiment: it uses a small stream (T=300),
a small number of null graphs, and a handful of seeds. Its job is to verify
that the pipeline runs and that the three sanity tests hold in aggregate.

Usage:
    python scripts/run_smoke.py [--streams 2] [--conditions NULL,K050,SIGNAL+,DECOY]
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

from ivrc.config import Config  # noqa: E402
from ivrc.evaluation import run_stream  # noqa: E402
from ivrc.generator import make_stream  # noqa: E402
from ivrc.metrics import aggregate_over_streams  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--conditions", default="NULL,K050,SIGNAL+,DECOY")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "smoke_results.json"))
    args = ap.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    methods = ("mechanism", "recency", "frequency", "one_hop", "random",
               "bm25", "ppr", "oracle")

    t0 = time.time()
    report: dict = {"config": "smoke", "streams_per_condition": args.streams,
                    "conditions": {}, "elapsed_sec": None}

    for cond in conditions:
        stream_aggs: dict[str, list] = {m: [] for m in methods}
        for s in range(args.streams):
            seed = args.seed0 + s
            cfg = Config.smoke(condition=cond, seed=seed)
            stream = make_stream(cfg.gen, cond, seed)
            res = run_stream(stream, cfg.mech, seed=seed, methods=methods)
            for m in methods:
                stream_aggs[m].append(res["aggregates"][m])
            report["conditions"].setdefault(cond, {"streams": 0, "methods": {}})
            report["conditions"][cond]["streams"] += 1
        for m in methods:
            agg = aggregate_over_streams(stream_aggs[m])
            report["conditions"][cond]["methods"][m] = agg.summary()

    report["elapsed_sec"] = round(time.time() - t0, 2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # console table
    keys = ["fire_rate", "rec@k", "prec@k", "far_rec@k", "far_prec",
            "far_mass+", "decoy_prec"]
    print(f"SMOKE RUN  streams/condition={args.streams}  elapsed={report['elapsed_sec']}s")
    for cond, data in report["conditions"].items():
        print(f"\n[{cond}]  n_streams={data['streams']}")
        print("  " + "method".ljust(11) + "".join(k.rjust(11) for k in keys))
        for m in methods:
            s = data["methods"][m]
            row = "  " + m.ljust(11)
            for k in keys:
                v = s.get(k, float("nan"))
                row += ("   nan" if v != v else f"{v:8.3f}").rjust(11)
            print(row)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
