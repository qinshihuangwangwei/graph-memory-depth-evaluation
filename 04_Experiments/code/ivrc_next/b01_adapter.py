"""B01 -> B02 adapter: export matched manifest, probe logs and metadata.

This is a plumbing bridge, not a confirmation experiment. It consumes a
`ControlledStream` (DEV skeleton) and writes exactly the files that
`ivrc_next.selectivity.load_input` expects. It never writes into historical
run directories and never issues an H2 verdict.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from ivrc.mechanism import last_occurrence

from .controlled_generator import ControlledStream
from .evaluation import Protocol, run_probe

METHODS = ("mechanism_p",)


def _probe_targets(controlled: ControlledStream, probe_t: int) -> tuple[list[int], list[int]]:
    truth = [p for p in controlled.stream.probes if p.t == probe_t]
    decoy = [p for p in controlled.stream.decoy_probes if p.t == probe_t]
    if len(truth) != 1 or len(decoy) != 1:
        raise ValueError(f"expected exactly one truth/decoy probe at t={probe_t}")
    return truth[0].targets, decoy[0].targets


def export_b02_inputs(controlled: ControlledStream, out_dir: str | Path, *,
                      evidence_id: str, method: str = "mechanism_p",
                      far_frac: float = 0.7, k: int = 5) -> dict:
    """Write manifest.csv, logs.jsonl and meta.json for one controlled stream."""
    if method not in METHODS:
        raise ValueError(f"adapter skeleton supports methods {METHODS}")
    if not isinstance(evidence_id, str) or not evidence_id.strip():
        raise ValueError("evidence_id must be nonempty")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    protocol = Protocol()
    manifest_rows = []
    log_rows = []
    probe_summary = []
    for i, pair in enumerate(controlled.pairs):
        targets, decoys = _probe_targets(controlled, pair.probe_t)
        if len(targets) != 1 or len(decoys) != 1:
            raise ValueError("skeleton adapter expects one target and one decoy per pair")
        t = pair.probe_t
        prefix = controlled.stream.items[:t]
        last = last_occurrence(prefix, t)
        t_dist = {tok: t - pos for tok, pos in last.items()
                  if tok in targets or tok in decoys}
        target, decoy = targets[0], decoys[0]
        if t_dist[target] <= far_frac * controlled.stream.T or t_dist[decoy] <= far_frac * controlled.stream.T:
            raise ValueError(f"pair {pair.matched_group} is not far at t={t}")
        stream_id = f"{controlled.condition}_{controlled.seed}_{i}"
        manifest_rows.append({
            "stream_id": stream_id, "probe_t": t,
            "candidate_id": target, "label": "target",
            "distance": t_dist[target], "far": "true",
            "matched_group": pair.matched_group, "evidence_id": evidence_id,
        })
        manifest_rows.append({
            "stream_id": stream_id, "probe_t": t,
            "candidate_id": decoy, "label": "decoy",
            "distance": t_dist[decoy], "far": "true",
            "matched_group": pair.matched_group, "evidence_id": evidence_id,
        })
        result = run_probe(controlled.stream, t, protocol, controlled.seed)
        item = result["methods"].get(method)
        if item is None:
            raise ValueError(f"method {method} missing from evaluation")
        status = item["status"]
        scores = {int(row[0]): float(row[1]) for row in (item["ranking_positive"] or [])}
        ranks = {int(row[0]): int(rank) for rank, row in enumerate(item["ranking_positive"] or [], 1)}
        selected = {int(row[0]) for row in item["topk"]} if status == "ok" else set()
        for cid in (target, decoy):
            log_rows.append({
                "stream_id": stream_id, "probe_t": t, "candidate_id": cid,
                "method": method, "score": scores.get(cid, 0.0),
                "rank": ranks.get(cid, 0),
                "selected": cid in selected,
                "status": status,
            })
        probe_summary.append({"stream_id": stream_id, "probe_t": t,
                              "method_status": status,
                              "target": target, "decoy": decoy})
    manifest_path = out / "matched_probe_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    logs_path = out / "probe_logs.jsonl"
    with logs_path.open("w", encoding="utf-8") as f:
        for row in log_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {
        "experiment_id": f"b01_{controlled.seed}_{controlled.condition}",
        "method": method, "far_frac": far_frac, "k": k,
        "seed_range": [controlled.seed, controlled.seed],
        "matched_evidence_id": evidence_id, "preregistered": False,
        "b01_arm": controlled.arm, "b01_condition": controlled.condition,
        "b01_attempts": controlled.attempts,
    }
    (out / "experiment_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"out_dir": str(out), "manifest": str(manifest_path),
            "logs": str(logs_path), "meta": str(out / "experiment_meta.json"),
            "n_streams": len(controlled.pairs), "probes": probe_summary}
