"""B01 pilot aggregation tests."""
import json
from pathlib import Path

import pytest

from ivrc_next.b01_pilot import run_pilot, summarize


def row(status="ok", condition="MATCHED", pairs=1, attempts=1, rejected=0,
        checks=""):
    return {
        "condition": condition, "arm": "TMS", "seed": 1, "pairs": pairs,
        "status": status, "attempts": attempts, "rejected_attempts": rejected,
        "n_matching": 1 if status == "ok" else 0,
        "min_distance": 150 if status == "ok" else None,
        "max_distance": 152 if status == "ok" else None,
        "mean_distance": 151.0 if status == "ok" else None,
        "max_degree_diff": 0 if status == "ok" else None,
        "max_weight_rel_diff": 0.0 if status == "ok" else None,
        "path_equal_all": status == "ok", "far_all": status == "ok",
        "failed_checks": checks, "error": "" if status == "ok" else "failed",
    }


def test_summarize_counts_and_rates():
    rows = [row(), row(condition="GIN"), row(status="failed", checks="both_far"),
            row(status="failed", checks="degree_equal,both_far")]
    s = summarize(rows)
    assert s["requested"] == 4
    assert s["success"] == 2
    assert s["failed"] == 2
    assert s["success_rate"] == 0.5
    assert s["failed_check_counts"]["both_far"] == 2
    assert s["by_condition"]["MATCHED"]["requested"] == 3
    assert s["by_condition"]["GIN"]["success"] == 1


def test_pilot_rejects_confirmation_seed_range(tmp_path):
    with pytest.raises(ValueError, match="DEV seeds 0-999"):
        run_pilot(tmp_path / "pilot", seed_start=990, n_seeds=20)


def test_pilot_writes_dev_only_outputs(tmp_path):
    out = tmp_path / "pilot"
    s = run_pilot(out, seed_start=0, n_seeds=2,
                  conditions=["MATCHED"], pairs=[1], max_attempts=8)
    assert s["requested"] == 2
    assert s["guard"]["dev_only"] is True
    for name in ("runs.csv", "pilot_summary.json", "failed_runs.json",
                 "completion.json"):
        assert (out / name).is_file()
    summary = json.loads((out / "pilot_summary.json").read_text(encoding="utf-8"))
    assert summary["requested"] == 2
    assert summary["seed_start"] == 0
    assert summary["n_seeds"] == 2
