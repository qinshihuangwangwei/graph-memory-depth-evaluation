#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A05: measure the current evaluation pipeline without changing behavior.

Inputs:
  - saved DEV smoke stream DECOY_7 (T=300, seed 7; existing artifact)
  - generated DEV seed 7 DECOY stream at full T=1000 (performance only; not saved)

No confirmation seeds (10000-10999) and no implementation run directory is
written. Reports median/IQR over repeated measurements plus an environment and
determinism check. This script is measurement, not an optimization or verdict.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

from ivrc.config import Config  # noqa: E402
from ivrc.generator import make_stream  # noqa: E402
from ivrc.mechanism import (activity_trace, build_graph,  # noqa: E402
                            derive_diffusion_params, diffusion)
from ivrc_next.evaluation import (Protocol, bm25_scores, ppr_scores,  # noqa: E402
                                  ppmi_scores, run_probe, run_stream)
from ivrc_next.validation import load_dev_stream, validate_stream  # noqa: E402

OUT = ROOT / "continuation_20261128" / "performance_results.json"
SAVED = ROOT / "implementation_2026-11-27" / "runs" / "dev_common_pool_smoke" / "DECOY_7_stream.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stats(samples: list[float]) -> dict:
    xs = sorted(samples)
    q = lambda p: xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]
    return {"n": len(xs), "median": statistics.median(xs), "mean": statistics.fmean(xs),
            "min": xs[0], "p25": q(.25), "p75": q(.75), "max": xs[-1]}


def measure(fn, repeats: int) -> dict:
    fn()  # warmup
    gc.collect()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return {"samples_s": samples, "stats_s": stats(samples)}


def env() -> dict:
    versions = {}
    for name in ("numpy", "scipy", "networkx", "pytest", "pandas", "statsmodels"):
        try:
            versions[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            versions[name] = None
    sources = sorted((CODE / "ivrc").glob("*.py")) + sorted((CODE / "ivrc_next").glob("*.py"))
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": versions,
        "thread_env": {k: os.environ.get(k) for k in
                       ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
    }


def bench_stream(label: str, stream, repeats_micro: int, repeats_stream: int) -> dict:
    cfg = Protocol().mech
    T = stream.T
    graph = build_graph(stream.items, cfg.window, cfg.gamma)
    trace = activity_trace(stream.items, T, cfg.h, cfg.beta)
    L, lam = derive_diffusion_params(graph, cfg)
    times = sorted({p.t for p in stream.probes} | {p.t for p in stream.decoy_probes})
    t_probe = times[-1]
    print(f"[{label}] T={T} probes={len(times)} nodes={len(graph.nodes)} L={L} lambda={lam:.4f}")
    result = {
        "label": label, "T": T, "n_probes": len(times), "n_nodes": len(graph.nodes),
        "L": L, "lambda": lam,
        "units": {
            "build_graph_full_T": measure(lambda: build_graph(stream.items, cfg.window, cfg.gamma), repeats_micro),
            "activity_trace_full_T": measure(lambda: activity_trace(stream.items, T, cfg.h, cfg.beta), repeats_micro),
            "derive_params": measure(lambda: derive_diffusion_params(graph, cfg), repeats_micro),
            "diffusion_L": measure(lambda: diffusion(graph.adj, trace, L, lam, graph.dbar, normalized=True), repeats_micro),
            "ppr_solve": measure(lambda: ppr_scores(graph, trace, 0.85), repeats_micro),
            "ppmi_svd": measure(lambda: ppmi_scores(graph, trace, 30), repeats_micro),
            "bm25": measure(lambda: bm25_scores(stream.items, trace, stream.vocab), repeats_micro),
            "run_probe_last": measure(lambda: run_probe(stream, t_probe, Protocol(), 7), repeats_micro),
            "run_stream": measure(lambda: run_stream(stream, Protocol(), 7), repeats_stream),
        },
        "scaling_build_graph": {},
    }
    for prefix_len in (100, 300, T):
        if prefix_len <= T:
            result["scaling_build_graph"][str(prefix_len)] = measure(
                lambda n=prefix_len: build_graph(stream.items[:n], cfg.window, cfg.gamma), repeats_micro)
    # Determinism/behaviour check: same dry run twice must serialize identically.
    a = run_stream(stream, Protocol(), 7)
    b = run_stream(stream, Protocol(), 7)
    result["deterministic"] = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    result["status"] = a["status"]
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats-micro", type=int, default=9)
    ap.add_argument("--repeats-stream", type=int, default=5)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    if args.repeats_micro < 1 or args.repeats_stream < 1:
        ap.error("repeats must be positive")

    saved = load_dev_stream(SAVED)
    validate_stream(saved)
    gen_cfg = Config.full("DECOY", 7)
    t0 = time.perf_counter()
    generated = make_stream(gen_cfg.gen, "DECOY", 7)
    gen_seconds = time.perf_counter() - t0
    validate_stream(generated)

    report = {
        "stage": "A05",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": env(),
        "inputs": {
            "saved": {"path": SAVED.relative_to(ROOT).as_posix(), "sha256": sha256(SAVED),
                      "condition": saved.condition, "seed": saved.meta.get("seed"), "T": saved.T},
            "generated_dev": {"condition": "DECOY", "seed": 7, "T": generated.T,
                              "source": "Config.full('DECOY', 7); performance-only, not saved",
                              "generation_seconds": gen_seconds},
        },
        "protocol": "common-pool-dev-v1; ungated P diffusion; k=5; 10 methods",
        "repeats": {"micro": args.repeats_micro, "stream": args.repeats_stream},
        "streams": {
            "saved_T300": bench_stream("saved_DECOY_7_T300", saved,
                                      args.repeats_micro, args.repeats_stream),
            "generated_T1000": bench_stream("generated_DECOY_7_T1000", generated,
                                           args.repeats_micro, args.repeats_stream),
        },
        "limitations": [
            "Single Windows host, one Python process; CPU/BLAS versions recorded below.",
            "Micro timings reuse the same graph/trace (CPU cache effects); medians are descriptive.",
            "Generator time is separate and excluded from run_stream.",
            "No optimization was applied; this is a baseline measurement, not a speedup claim.",
            "No confirmation stream was read, generated, or written.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "saved_run_stream_median_s": report["streams"]["saved_T300"]["units"]["run_stream"]["stats_s"]["median"],
        "generated_run_stream_median_s": report["streams"]["generated_T1000"]["units"]["run_stream"]["stats_s"]["median"],
        "saved_deterministic": report["streams"]["saved_T300"]["deterministic"],
        "generated_deterministic": report["streams"]["generated_T1000"]["deterministic"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
