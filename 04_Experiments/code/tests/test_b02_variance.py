"""B02 variance pilot aggregation tests."""
import json
from pathlib import Path

import pytest

from ivrc_next.b02_variance import power_n, run_variance_pilot, summarize_deltas


def test_summarize_deltas_and_power():
    s = summarize_deltas([0.0, 0.0, 1.0])
    assert s["n"] == 3
    assert s["mean"] == pytest.approx(1 / 3)
    assert s["sd"] > 0
    assert power_n(0.30, 0.20, margin=0.10) == 78


def test_variance_seed_guard(tmp_path):
    with pytest.raises(ValueError, match="DEV seeds 0-999"):
        run_variance_pilot(tmp_path / "v", seed_start=995, n_seeds=10)


def test_variance_pilot_writes_summary_without_h2(tmp_path):
    out = tmp_path / "v"
    s = run_variance_pilot(out, seed_start=0, n_seeds=2,
                           conditions=["MATCHED"], pairs=1, max_attempts=8)
    assert s["status"] == "dev_variance_pilot_only"
    assert s["guard"]["dev_only"] is True
    assert s["by_condition"]["MATCHED"]["requested"] == 2
    assert "H2_verdict" not in json.dumps(s)
    assert (out / "variance_summary.json").is_file()
    assert (out / "deltas.csv").is_file()
