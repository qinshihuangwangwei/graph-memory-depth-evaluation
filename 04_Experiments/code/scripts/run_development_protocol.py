"""Isolated DEV-only common-pool smoke runner; never accepts confirmation seeds.

Uses the old generator to check new evaluation plumbing, not a controlled
competition experiment or H2 confirmation. Raw artifacts are saved per stream.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

from ivrc.config import Config, PRIMARY_CONDITIONS
from ivrc.generator import make_stream
from ivrc_next.evaluation import Protocol, run_stream, VERSION

RUNS = ROOT / "implementation_2026-11-27/runs"
RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL",
                  *(f"COM{i}" for i in range(1, 10)),
                  *(f"LPT{i}" for i in range(1, 10))}
NAME_PATTERN = __import__("re").compile(r"[A-Za-z0-9_-]{1,80}")


def validate_run_name(name: str) -> str:
    """Reject names that are ambiguous, non-portable or Windows-reserved."""
    if not isinstance(name, str) or not name:
        raise ValueError("run name must be a non-empty string")
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError("run name must use 1-80 letters, digits, _ or -")
    if name.upper() in RESERVED_NAMES or name.upper().split(".")[0] in RESERVED_NAMES:
        raise ValueError(f"run name {name!r} is reserved on Windows")
    if name != name.strip() or name.endswith("."):
        raise ValueError("run name must not end with a space or dot")
    return name


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def environment():
    versions = {}
    for name in ("numpy", "scipy", "networkx", "pytest", "pandas", "statsmodels"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    sources = sorted((CODE / "ivrc").glob("*.py")) + sorted((CODE / "ivrc_next").glob("*.py")) + [Path(__file__)]
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "packages": versions,
            "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "source_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            "ppr_backend": "numpy.linalg.solve, weighted P, dangling rows use personalization",
            "svd_backend": "numpy.linalg.svd, full deterministic decomposition, no random fallback"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--streams", type=int, default=1, help="Per condition, DEV seeds 0..999 only")
    ap.add_argument("--conditions", nargs="+", choices=PRIMARY_CONDITIONS, default=["NULL", "SIGNAL+", "DECOY"])
    ap.add_argument("--name", default="dev_common_pool_smoke")
    args = ap.parse_args(argv)
    if args.streams < 1 or args.seed0 < 0 or args.seed0 + args.streams > 1000:
        ap.error("This runner accepts only DEV seeds 0..999; confirmation/new confirmation runs are disabled")
    if len(set(args.conditions)) != len(args.conditions):
        ap.error("Duplicate conditions are not allowed")
    try:
        validate_run_name(args.name)
    except ValueError as exc:
        ap.error(str(exc))

    out = RUNS / args.name
    # Atomic reservation before generation; no check-then-overwrite window.
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    entries = []
    try:
        write_json(out / "RUN.lock", {"started_utc": started, "scope": "one exclusive DEV output directory"})
        plan = {"protocol": VERSION, "status": "DEV_ONLY_NOT_PREREGISTERED",
                "started_utc": started, "arguments": vars(args),
                "scope": "legacy smoke generator; common-pool evaluation plumbing only",
                "new_controlled_generator": False,
                "H1_verdict": None, "H2_verdict": None, "environment": environment()}
        write_json(out / "plan.json", plan)
        for cond in args.conditions:
            for seed in range(args.seed0, args.seed0 + args.streams):
                small = Config.smoke(cond, seed)
                cfg = replace(small.mech, activation="always", null_B=0)
                protocol = Protocol(mech=cfg)
                stream = make_stream(small.gen, cond, seed)
                result = run_stream(stream, protocol, seed)
                raw = {"schema_version": "dev-stream-v1", "condition": cond, "seed": seed,
                       "items": stream.items.tolist(), "positions_before_overwrites": stream.pos,
                       "occurrences_after_overwrites": stream.occurrences,
                       "truth_edges": stream.truth_edges, "bridged": stream.bridged,
                       "decoys": stream.decoys, "vocab": stream.vocab,
                       "truth_probes": [asdict(p) for p in stream.probes],
                       "decoy_probes": [asdict(p) for p in stream.decoy_probes], "meta": stream.meta,
                       "limitations": ["Original bridge overwrite slots are not instrumented",
                                       "No independent frequency/path/matching control",
                                       "No verified target-decoy matched probe manifest"]}
                filename = f"{cond.replace('+', 'plus')}_{seed}"
                raw_path = out / f"{filename}_stream.json"
                write_json(raw_path, raw)
                result["raw_stream_sha256"] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
                write_json(out / f"{filename}_evaluation.json", result)
                entries.append({"condition": cond, "seed": seed, "raw_stream": raw_path.name,
                                "evaluation": f"{filename}_evaluation.json", "status": result["status"],
                                "failure_counts": result["failure_counts"], "empty_counts": result["empty_counts"]})
        failed = any(e["status"] == "incomplete" for e in entries)
        final = {"status": "incomplete" if failed else "dev_computation_complete",
                 "scientific_status": "not_confirmatory; no H1/H2 acceptance",
                 "finished_utc": datetime.now(timezone.utc).isoformat(), "entries": entries}
        write_json(out / "completion.json", final)
        print(json.dumps({"output": str(out), "status": final["status"], "streams": len(entries),
                          "H2": "needs_input: matched probe evidence"}, ensure_ascii=True))
        return 2 if failed else 0
    except BaseException as exc:
        write_json(out / "aborted.json", {"status": "aborted", "type": type(exc).__name__, "message": str(exc),
                                          "finished_utc": datetime.now(timezone.utc).isoformat(), "completed_entries": entries})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
