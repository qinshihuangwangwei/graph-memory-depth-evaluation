"""B01 positive-control condition tests (assay sensitivity, not H2)."""
import tempfile

import pytest

from ivrc_next.b01_adapter import export_b02_inputs
from ivrc_next.controlled_generator import generate_controlled
from ivrc_next.selectivity import compute_selectivity, load_input


def test_positive_control_is_labeled_and_has_one_pair():
    c = generate_controlled(7, "TMS", condition="POSITIVE_CONTROL")
    assert c.positive_control is True
    assert c.condition == "POSITIVE_CONTROL"
    assert len(c.pairs) == 1
    assert c.pair.target != c.pair.decoy
    assert c.stream.probes[0].targets == [c.pair.target]
    assert c.stream.decoy_probes[0].targets == [c.pair.decoy]


def test_positive_control_requires_one_pair_and_no_fault():
    with pytest.raises(ValueError, match="exactly one pair"):
        generate_controlled(7, "TMS", condition="POSITIVE_CONTROL", n_pairs=2)
    with pytest.raises(ValueError, match="cannot be combined"):
        generate_controlled(7, "TMS", condition="POSITIVE_CONTROL",
                            fault_mode="distance")


def test_graded_pc_fraction_controls_prevalence():
    applied = sum(
        generate_controlled(seed, "TMS", condition="POSITIVE_CONTROL",
                            pc_fraction=0.10).metadata["pc_applied"]
        for seed in range(100)
    )
    assert applied == 10


def test_pc_fraction_must_be_in_unit_interval():
    with pytest.raises(ValueError, match="pc_fraction"):
        generate_controlled(7, "TMS", condition="POSITIVE_CONTROL",
                            pc_fraction=0.0)


def test_positive_control_yields_target_advantage():
    c = generate_controlled(7, "TMS", condition="POSITIVE_CONTROL")
    with tempfile.TemporaryDirectory() as tmp:
        e = export_b02_inputs(c, tmp + "/x", evidence_id="PC")
        data = load_input(e["manifest"], e["logs"], e["meta"])
        report = compute_selectivity(data, n_boot=100, seed=0)
    assert report["H2_verdict"] is None
    assert report["mean_delta"] == pytest.approx(1.0)
    sid = next(iter(report["per_probe"]))
    probe = report["per_probe"][sid][0]
    assert probe["target_recall"] == 1.0
    assert probe["decoy_recall"] == 0.0
