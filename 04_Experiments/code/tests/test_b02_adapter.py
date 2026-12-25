"""B01→B02 adapter tests."""
import json
from pathlib import Path

import pytest

from ivrc_next.b01_adapter import export_b02_inputs
from ivrc_next.controlled_generator import generate_controlled
from ivrc_next.selectivity import compute_selectivity, load_input


def test_tms_adapter_roundtrip(tmp_path):
    controlled = generate_controlled(7, "TMS", n_pairs=2)
    out = tmp_path / "export"
    result = export_b02_inputs(controlled, out, evidence_id="EV-TEST",
                               far_frac=0.7, k=5)
    assert result["n_streams"] == 2
    assert Path(result["manifest"]).is_file()
    assert Path(result["logs"]).is_file()
    assert Path(result["meta"]).is_file()
    data = load_input(result["manifest"], result["logs"], result["meta"])
    report = compute_selectivity(data, n_boot=100, seed=0)
    assert report["n_streams"] == 2
    assert report["H2_verdict"] is None
    assert report["status"] == "descriptive_only"
    assert report["missing"] == []
    assert len(data.manifest) == 4
    assert len(data.logs) == 4


def test_lpc_adapter_uses_swapped_labels(tmp_path):
    controlled = generate_controlled(7, "LPC")
    out = tmp_path / "export"
    result = export_b02_inputs(controlled, out, evidence_id="EV-LPC")
    rows = list(__import__("csv").DictReader(open(result["manifest"], encoding="utf-8")))
    target_row = next(r for r in rows if r["label"] == "target")
    assert int(target_row["candidate_id"]) == controlled.pair.decoy
    assert int(target_row["candidate_id"]) != controlled.pair.target


def test_non_far_pair_is_rejected(tmp_path):
    controlled = generate_controlled(7, "TMS")
    with pytest.raises(ValueError, match="not far"):
        export_b02_inputs(controlled, tmp_path / "export", evidence_id="EV",
                          far_frac=0.99)


def test_invalid_method_is_rejected(tmp_path):
    controlled = generate_controlled(7, "TMS")
    with pytest.raises(ValueError, match="supports methods"):
        export_b02_inputs(controlled, tmp_path / "export", evidence_id="EV",
                          method="not_a_method")


def test_meta_records_dev_plumbing_only(tmp_path):
    controlled = generate_controlled(7, "GIN")
    result = export_b02_inputs(controlled, tmp_path / "export", evidence_id="EV-GIN")
    meta = json.loads(Path(result["meta"]).read_text(encoding="utf-8"))
    assert meta["preregistered"] is False
    assert meta["b01_condition"] == "GIN"
    assert meta["seed_range"] == [7, 7]
    assert meta["matched_evidence_id"] == "EV-GIN"
