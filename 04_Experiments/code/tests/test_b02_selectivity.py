"""B02 skeleton tests: strict matched-input validation and descriptive selectivity."""
import csv
import json
from pathlib import Path

import pytest

from ivrc_next import selectivity as sel


def write_fixture(tmp_path: Path, *, seed_range=(0, 9), logs_rows=None,
                  manifest_rows=None, meta_extra=None):
    meta = {
        "experiment_id": "b02_fixture",
        "method": "mechanism_p",
        "far_frac": 0.7,
        "k": 2,
        "seed_range": list(seed_range),
        "matched_evidence_id": "fixture-evidence",
    }
    if meta_extra:
        meta.update(meta_extra)
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if manifest_rows is None:
        manifest_rows = [
            {"stream_id": "s1", "probe_t": 8, "candidate_id": 10, "label": "target",
             "distance": 7, "far": True, "matched_group": "g1", "evidence_id": "fixture-evidence"},
            {"stream_id": "s1", "probe_t": 8, "candidate_id": 20, "label": "decoy",
             "distance": 7, "far": True, "matched_group": "g1", "evidence_id": "fixture-evidence"},
            {"stream_id": "s2", "probe_t": 8, "candidate_id": 12, "label": "target",
             "distance": 7, "far": True, "matched_group": "g2", "evidence_id": "fixture-evidence"},
            {"stream_id": "s2", "probe_t": 8, "candidate_id": 22, "label": "decoy",
             "distance": 7, "far": True, "matched_group": "g2", "evidence_id": "fixture-evidence"},
        ]
    with (tmp_path / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0]))
        w.writeheader()
        w.writerows(manifest_rows)
    if logs_rows is None:
        logs_rows = [
            {"stream_id": "s1", "probe_t": 8, "candidate_id": 10, "method": "mechanism_p",
             "rank": 1, "selected": True, "status": "ok"},
            {"stream_id": "s1", "probe_t": 8, "candidate_id": 20, "method": "mechanism_p",
             "rank": 2, "selected": False, "status": "ok"},
            {"stream_id": "s2", "probe_t": 8, "candidate_id": 12, "method": "mechanism_p",
             "rank": 2, "selected": False, "status": "ok"},
            {"stream_id": "s2", "probe_t": 8, "candidate_id": 22, "method": "mechanism_p",
             "rank": 1, "selected": True, "status": "ok"},
        ]
    with (tmp_path / "logs.jsonl").open("w", encoding="utf-8") as f:
        for row in logs_rows:
            f.write(json.dumps(row) + "\n")
    return tmp_path / "manifest.csv", tmp_path / "logs.jsonl", tmp_path / "meta.json"


def test_valid_input_and_descriptive_delta(tmp_path):
    paths = write_fixture(tmp_path)
    data = sel.load_input(*paths)
    out = sel.compute_selectivity(data, n_boot=200, seed=7)
    assert out["status"] == "descriptive_only"
    assert out["H2_verdict"] is None
    assert out["n_streams"] == 2
    assert out["stream_deltas"] == {"s1": 1.0, "s2": -1.0}
    assert out["mean_delta"] == pytest.approx(0.0)
    assert out["bootstrap_95ci"][0] <= 0 <= out["bootstrap_95ci"][1]
    assert out["n_boot"] == 200


def test_seed_range_must_not_overlap_historical_confirmation(tmp_path):
    paths = write_fixture(tmp_path, seed_range=(9999, 10001))
    with pytest.raises(ValueError, match="10000-10999"):
        sel.load_input(*paths)


def test_target_and_decoy_candidates_must_not_overlap(tmp_path):
    rows = [
        {"stream_id": "s1", "probe_t": 8, "candidate_id": 10, "label": "target",
         "distance": 7, "far": True, "matched_group": "g1", "evidence_id": "fixture-evidence"},
        {"stream_id": "s1", "probe_t": 8, "candidate_id": 10, "label": "decoy",
         "distance": 7, "far": True, "matched_group": "g1", "evidence_id": "fixture-evidence"},
    ]
    paths = write_fixture(tmp_path, manifest_rows=rows)
    with pytest.raises(ValueError, match="overlap"):
        sel.load_input(*paths)


def test_matched_group_must_pair_both_labels(tmp_path):
    rows = [
        {"stream_id": "s1", "probe_t": 8, "candidate_id": 10, "label": "target",
         "distance": 7, "far": True, "matched_group": "g1", "evidence_id": "fixture-evidence"},
        {"stream_id": "s1", "probe_t": 8, "candidate_id": 20, "label": "decoy",
         "distance": 7, "far": True, "matched_group": "g2", "evidence_id": "fixture-evidence"},
    ]
    paths = write_fixture(tmp_path, manifest_rows=rows)
    with pytest.raises(ValueError, match="matched_group"):
        sel.load_input(*paths)


def test_unbalanced_far_counts_are_rejected(tmp_path):
    rows = [
        {"stream_id": "s1", "probe_t": 8, "candidate_id": 10, "label": "target",
         "distance": 7, "far": True, "matched_group": "g1", "evidence_id": "fixture-evidence"},
        {"stream_id": "s1", "probe_t": 8, "candidate_id": 11, "label": "target",
         "distance": 7, "far": True, "matched_group": "g2", "evidence_id": "fixture-evidence"},
        {"stream_id": "s1", "probe_t": 8, "candidate_id": 20, "label": "decoy",
         "distance": 7, "far": True, "matched_group": "g1", "evidence_id": "fixture-evidence"},
    ]
    paths = write_fixture(tmp_path, manifest_rows=rows)
    with pytest.raises(ValueError, match="not matched"):
        sel.load_input(*paths)


def test_missing_log_is_rejected_not_zeroed(tmp_path):
    rows = [
        {"stream_id": "s1", "probe_t": 8, "candidate_id": 10, "method": "mechanism_p",
         "rank": 1, "selected": True, "status": "ok"},
        {"stream_id": "s1", "probe_t": 8, "candidate_id": 20, "method": "mechanism_p",
         "rank": 2, "selected": False, "status": "ok"},
        {"stream_id": "s2", "probe_t": 8, "candidate_id": 12, "method": "mechanism_p",
         "rank": 2, "selected": False, "status": "ok"},
    ]
    paths = write_fixture(tmp_path, logs_rows=rows)
    with pytest.raises(ValueError, match="no log row"):
        sel.load_input(*paths)


def test_error_status_marks_probe_incomplete_not_zero(tmp_path):
    paths = write_fixture(tmp_path)
    data = sel.load_input(*paths)
    # make s2's row fail; s1 remains valid
    for row in data.logs:
        if row["stream_id"] == "s2" and row["candidate_id"] == 22:
            row["status"] = "error"
    out = sel.compute_selectivity(data, n_boot=50, seed=1)
    assert out["n_streams"] == 1
    assert out["stream_deltas"] == {"s1": 1.0}
    assert any(m["reason"] == "method_error_or_incomplete" for m in out["missing"])


def test_empty_output_is_valid_zero_not_incomplete(tmp_path):
    paths = write_fixture(tmp_path)
    data = sel.load_input(*paths)
    for row in data.logs:
        row["status"] = "empty"
        row["selected"] = False
    out = sel.compute_selectivity(data, n_boot=50, seed=1)
    assert out["n_streams"] == 2
    assert out["mean_delta"] == pytest.approx(0.0)
    assert out["n_empty_output_probes"] == 2
    assert not any(m["reason"] == "method_error_or_incomplete" for m in out["missing"])


def test_bootstrap_is_deterministic(tmp_path):
    paths = write_fixture(tmp_path)
    data = sel.load_input(*paths)
    a = sel.compute_selectivity(data, n_boot=100, seed=42)
    b = sel.compute_selectivity(data, n_boot=100, seed=42)
    assert a["bootstrap_95ci"] == b["bootstrap_95ci"]
    assert a["mean_delta"] == b["mean_delta"]
