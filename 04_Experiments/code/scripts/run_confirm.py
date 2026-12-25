#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_confirm.py — ONE-SHOT confirmatory run on test seeds 10000–10999.

Frozen design (prereg v1.0):
  * 6 conditions: NULL, K025, K050, K075, SIGNAL+, DECOY
  * 150 streams per condition, seeds 10000 … 10149
  * continuous activation (no gate), T=1000, N_ev=80, episodes=10, k=5
  * methods: mechanism + 8 information-matched baselines

This script refuses to run without --i-know-this-touches-test-seeds and refuses
to overwrite an existing output file. Test seeds may be touched once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from ivrc.config import PRIMARY_CONDITIONS, Config  # noqa: E402
from ivrc.evaluation import run_stream  # noqa: E402
from ivrc.generator import make_stream  # noqa: E402

METHODS = ("mechanism", "recency", "frequency", "one_hop", "random",
           "bm25", "ppr", "ppmi_svd", "oracle")
TEST_SEED_LO, TEST_SEED_HI = 10000, 10999


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_one(task: tuple[str, int]) -> tuple[str, int, dict, float]:
    import time as _time
    cond, seed = task
    t0 = _time.time()
    cfg = Config.full(cond, seed)
    stream = make_stream(cfg.gen, cond, seed)
    res = run_stream(stream, cfg.mech, seed=seed, methods=METHODS)
    out = {m: res["aggregates"][m].summary() for m in METHODS}
    return cond, seed, out, round(_time.time() - t0, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=150)
    ap.add_argument("--seed0", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=str(CODE_ROOT / "outputs" / "confirm_results.json"))
    ap.add_argument("--i-know-this-touches-test-seeds", action="store_true",
                    required=True)
    args = ap.parse_args()

    seeds = list(range(args.seed0, args.seed0 + args.streams))
    if args.seed0 < TEST_SEED_LO or seeds[-1] > TEST_SEED_HI:
        raise SystemExit(f"seeds must lie in {TEST_SEED_LO}–{TEST_SEED_HI}")
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; confirmatory run is one-shot")
    prereg = WORKSPACE / "guides" / "prereg_draft.md"
    if not prereg.exists():
        raise SystemExit("preregistration not found")

    tasks = [(cond, seed) for cond in PRIMARY_CONDITIONS for seed in seeds]
    t0 = time.time()
    results: dict[str, dict[str, list]] = {c: {m: [] for m in METHODS}
                                           for c in PRIMARY_CONDITIONS}
    seed_order: dict[tuple[str, int], int] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for cond, seed, out, secs in ex.map(run_one, tasks, chunksize=4):
            for m in METHODS:
                results[cond][m].append((seed, out[m], secs))
            done += 1
            if done % 90 == 0:
                print(f"  finished {done}/{len(tasks)} streams "
                      f"({time.time() - t0:.0f}s)", flush=True)

    payload: dict = {
        "status": "confirmatory",
        "freeze": {
            "prereg_sha256": sha256_file(prereg),
            "run_confirm_sha256": sha256_file(Path(__file__)),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "config": {
            "T": 1000, "events": 80, "clusters": 10,
            "streams": args.streams, "seed0": args.seed0,
            "activation": "always", "k": 5, "L": 3, "h_ref": 20,
        },
        "seeds": seeds,
        "conditions": {},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    for cond in PRIMARY_CONDITIONS:
        payload["conditions"][cond] = {}
        for m in METHODS:
            rows = sorted(results[cond][m], key=lambda r: r[0])
            payload["conditions"][cond][m] = [
                {k: v for k, v in row[1].items()} for row in rows
            ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    lock = out_path.with_suffix(".lock")
    lock.write_text(json.dumps(payload["freeze"], indent=2), encoding="utf-8")
    print(f"wrote {out_path} in {payload['elapsed_sec']} s")
    print(json.dumps(payload["freeze"], indent=2))


if __name__ == "__main__":
    main()
