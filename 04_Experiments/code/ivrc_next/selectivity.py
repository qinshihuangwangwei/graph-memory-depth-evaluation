"""B02 skeleton: target–decoy selectivity input validation and descriptive analysis.

This module does NOT run an experiment, does NOT read historical confirmation
logs, and does NOT issue an H2 verdict. It only validates a preregistration
manifest + per-probe log schema and returns descriptive paired statistics.
The margin/decision rule is intentionally absent until B02 pilot/preregistration.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

FORBIDDEN_SEED_MIN = 10000
FORBIDDEN_SEED_MAX = 10999
LABELS = {"target", "decoy"}


@dataclass(frozen=True)
class SelectivityInput:
    experiment_id: str
    method: str
    far_frac: float
    k: int
    seed_range: tuple[int, int]
    matched_evidence_id: str
    manifest: list[dict]
    logs: list[dict]


def _parse_bool(value, name):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _parse_int(value, name):
    try:
        text = str(value).strip()
        if text == "" or text.lower() in {"nan", "none", "null"}:
            raise ValueError
        return int(text)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _parse_float(value, name):
    try:
        out = float(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("experiment metadata must be a JSON object")
    return data


def _read_manifest(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("matched manifest is empty")
    required = {"stream_id", "probe_t", "candidate_id", "label", "distance",
                "far", "matched_group", "evidence_id"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"manifest missing columns: {sorted(missing)}")
    out = []
    for i, row in enumerate(rows, start=2):
        label = str(row["label"]).strip().lower()
        if label not in LABELS:
            raise ValueError(f"row {i}: label must be target/decoy")
        out.append({
            "stream_id": str(row["stream_id"]).strip(),
            "probe_t": _parse_int(row["probe_t"], "probe_t"),
            "candidate_id": _parse_int(row["candidate_id"], "candidate_id"),
            "label": label,
            "distance": _parse_int(row["distance"], "distance"),
            "far": _parse_bool(row["far"], "far"),
            "matched_group": str(row["matched_group"]).strip(),
            "evidence_id": str(row["evidence_id"]).strip(),
        })
    return out


def _read_logs(path: Path) -> list[dict]:
    out = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"log line {line_no} must be an object")
        required = {"stream_id", "probe_t", "candidate_id", "method", "rank",
                    "selected", "status"}
        missing = required - set(row)
        if missing:
            raise ValueError(f"log line {line_no} missing fields: {sorted(missing)}")
        out.append({
            "stream_id": str(row["stream_id"]),
            "probe_t": _parse_int(row["probe_t"], "log probe_t"),
            "candidate_id": _parse_int(row["candidate_id"], "log candidate_id"),
            "method": str(row["method"]),
            "rank": _parse_int(row["rank"], "rank"),
            "selected": _parse_bool(row["selected"], "selected"),
            "status": str(row["status"]).strip().lower(),
        })
    if not out:
        raise ValueError("per-probe log is empty")
    return out


def validate_input(meta: dict, manifest: list[dict], logs: list[dict]) -> SelectivityInput:
    required = {"experiment_id", "method", "far_frac", "k", "seed_range",
                "matched_evidence_id"}
    missing = required - set(meta)
    if missing:
        raise ValueError(f"experiment metadata missing: {sorted(missing)}")
    experiment_id = str(meta["experiment_id"]).strip()
    if not experiment_id:
        raise ValueError("experiment_id must be nonempty")
    seed_range = meta["seed_range"]
    if (not isinstance(seed_range, (list, tuple)) or len(seed_range) != 2
            or not all(isinstance(x, int) for x in seed_range)
            or seed_range[0] > seed_range[1]):
        raise ValueError("seed_range must be [min, max] integers")
    lo, hi = int(seed_range[0]), int(seed_range[1])
    if not (hi < FORBIDDEN_SEED_MIN or lo > FORBIDDEN_SEED_MAX):
        raise ValueError("B02 must use independent seeds; 10000-10999 are forbidden")
    far_frac = _parse_float(meta["far_frac"], "far_frac")
    if not 0 < far_frac < 1:
        raise ValueError("far_frac must be in (0,1)")
    k = _parse_int(meta["k"], "k")
    if k < 1:
        raise ValueError("k must be positive")
    method = str(meta["method"]).strip()
    if not method:
        raise ValueError("method must be nonempty")
    evidence = str(meta["matched_evidence_id"]).strip()
    if not evidence:
        raise ValueError("matched_evidence_id must be nonempty")
    if any(row["evidence_id"] != evidence for row in manifest):
        raise ValueError("manifest evidence_id must match matched_evidence_id")
    if not manifest:
        raise ValueError("manifest is empty")
    row_key = lambda r: (r["stream_id"], r["probe_t"], r["candidate_id"])
    seen = set()
    for r in manifest:
        if row_key(r) in seen:
            raise ValueError(f"duplicate/overlapping manifest row: {row_key(r)}")
        seen.add(row_key(r))
        if r["distance"] < 0:
            raise ValueError("distance must be nonnegative")
    # Each probe needs at least one far target and one far decoy, equal counts
    # under the one-to-one matching design; far is defined by the manifest.
    grouped: dict[tuple[str, int], dict[str, list[dict]]] = {}
    for r in manifest:
        grouped.setdefault((r["stream_id"], r["probe_t"]), {"target": [], "decoy": []})
        grouped[(r["stream_id"], r["probe_t"])][r["label"]].append(r)
    for key_pt, g in grouped.items():
        far_t = [r for r in g["target"] if r["far"]]
        far_d = [r for r in g["decoy"] if r["far"]]
        if not far_t or not far_d:
            raise ValueError(f"probe {key_pt} needs >=1 far target and far decoy")
        if len(far_t) != len(far_d):
            raise ValueError(f"probe {key_pt} far target/decoy counts are not matched")
        ids_t = {r["candidate_id"] for r in far_t}
        ids_d = {r["candidate_id"] for r in far_d}
        if ids_t & ids_d:
            raise ValueError(f"probe {key_pt} target/decoy candidates overlap")
        groups = {r["matched_group"] for r in far_t + far_d}
        if "" in groups:
            raise ValueError(f"probe {key_pt} has empty matched_group")
        # Every matched group must contain both labels.
        for mg in groups:
            labels = {r["label"] for r in far_t + far_d if r["matched_group"] == mg}
            if labels != LABELS:
                raise ValueError(f"matched_group {mg!r} does not pair target and decoy")
    # Logs: one row per method/candidate/probe; only the declared method is used.
    method_logs = [r for r in logs if r["method"] == method]
    if not method_logs:
        raise ValueError(f"no logs for declared method {method!r}")
    log_keys = set()
    for r in method_logs:
        lk = (r["stream_id"], r["probe_t"], r["candidate_id"])
        if lk in log_keys:
            raise ValueError(f"duplicate log row: {lk}")
        log_keys.add(lk)
    # Every far manifest candidate must have a log row; missing/error is counted,
    # never silently dropped into a zero.
    for r in manifest:
        if not r["far"]:
            continue
        if row_key(r) not in log_keys:
            raise ValueError(f"far candidate has no log row: {row_key(r)}")
    return SelectivityInput(
        experiment_id=experiment_id, method=method, far_frac=far_frac, k=k,
        seed_range=(lo, hi), matched_evidence_id=evidence,
        manifest=manifest, logs=method_logs,
    )


def load_input(manifest_path: str | Path, logs_path: str | Path,
               meta_path: str | Path) -> SelectivityInput:
    """Load and validate a B02 matched manifest, per-probe log and metadata."""
    meta = _read_json(Path(meta_path))
    manifest = _read_manifest(Path(manifest_path))
    logs = _read_logs(Path(logs_path))
    return validate_input(meta, manifest, logs)


def compute_selectivity(data: SelectivityInput, *, n_boot: int = 10000,
                        seed: int = 0) -> dict:
    """Descriptive per-stream selectivity; no H2 verdict and no margin decision."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    by_probe: dict[tuple[str, int], dict] = {}
    for r in data.manifest:
        if not r["far"]:
            continue
        key = (r["stream_id"], r["probe_t"])
        slot = by_probe.setdefault(key, {"target": set(), "decoy": set()})
        slot[r["label"]].add(r["candidate_id"])
    log_map = {(r["stream_id"], r["probe_t"], r["candidate_id"]): r
               for r in data.logs}
    per_stream: dict[str, list[dict]] = {}
    missing = []
    empty_probes = 0
    for (stream, t), labels in sorted(by_probe.items()):
        targets = labels["target"]
        decoys = labels["decoy"]
        if not targets or not decoys:
            missing.append({"stream_id": stream, "probe_t": t,
                            "reason": "missing_far_label_set"})
            continue
        selected = set()
        statuses = []
        failed = False
        for cid in sorted(targets | decoys):
            row = log_map.get((stream, t, cid))
            if row is None:
                missing.append({"stream_id": stream, "probe_t": t,
                                "candidate_id": cid, "reason": "missing_log"})
                failed = True
                continue
            status = row["status"]
            statuses.append(status)
            if status == "error" or status not in {"ok", "empty"}:
                missing.append({"stream_id": stream, "probe_t": t,
                                "candidate_id": cid, "reason": f"status_{status}"})
                failed = True
                continue
            if status == "empty" and row["selected"]:
                raise ValueError("empty output cannot select a candidate")
            if status == "ok" and row["selected"]:
                selected.add(cid)
        if failed:
            # Errors are incomplete; empty is a valid zero retrieval result.
            missing.append({"stream_id": stream, "probe_t": t,
                            "reason": "method_error_or_incomplete"})
            continue
        if all(s == "empty" for s in statuses):
            empty_probes += 1
        target_recall = len(selected & targets) / len(targets)
        decoy_recall = len(selected & decoys) / len(decoys)
        per_stream.setdefault(stream, []).append({
            "probe_t": t, "n_target": len(targets), "n_decoy": len(decoys),
            "target_recall": target_recall, "decoy_recall": decoy_recall,
            "delta": target_recall - decoy_recall,
        })
    stream_deltas = {s: float(np.mean([p["delta"] for p in probes]))
                     for s, probes in per_stream.items() if probes}
    if not stream_deltas:
        raise ValueError("no eligible stream/probe after log and status checks")
    values = np.array(list(stream_deltas.values()), dtype=float)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    n = len(values)
    for i in range(n_boot):
        boot[i] = float(np.mean(values[rng.integers(0, n, size=n)]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "status": "descriptive_only",
        "experiment_id": data.experiment_id,
        "method": data.method,
        "matched_evidence_id": data.matched_evidence_id,
        "H2_verdict": None,
        "decision_rule": "not_evaluated_until_preregistered_margin",
        "n_streams": n,
        "n_probes_used": sum(len(v) for v in per_stream.values()),
        "n_empty_output_probes": empty_probes,
        "stream_deltas": {k: round(v, 12) for k, v in sorted(stream_deltas.items())},
        "mean_delta": float(values.mean()),
        "median_delta": float(np.median(values)),
        "bootstrap_95ci": [float(lo), float(hi)],
        "n_boot": n_boot,
        "bootstrap_seed": seed,
        "missing": missing,
        "per_probe": {s: probes for s, probes in sorted(per_stream.items())},
        "limitations": [
            "Descriptive only; margin/alpha family are not fixed until B02 pilot/preregistration.",
            "Depends on the supplied matched manifest and logs; matching adequacy is not re-verified here.",
            "No historical confirmation seed (10000-10999) is accepted.",
        ],
    }
