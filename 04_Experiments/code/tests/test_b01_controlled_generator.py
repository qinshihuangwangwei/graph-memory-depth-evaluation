"""B01 skeleton tests: DEV-only, deterministic, balanced matched pair."""
import numpy as np
import pytest

from ivrc.generator import Probe, Stream
from ivrc_next.controlled_generator import (ARMS, ControlledPair, GenerationError,
                                            generate_controlled)
from ivrc_next.validation import validate_stream


def test_tms_stream_is_structurally_valid():
    result = generate_controlled(7, "TMS")
    validate_stream(result.stream)
    assert result.pair.target != result.pair.decoy
    assert result.pair.cue not in {result.pair.target, result.pair.decoy}
    assert result.pair.filler not in {result.pair.target, result.pair.decoy, result.pair.cue}
    assert result.stream.T == 200
    assert len(result.stream.probes) == 1
    assert len(result.stream.decoy_probes) == 1


def test_same_seed_is_deterministic():
    a = generate_controlled(7, "TMS")
    b = generate_controlled(7, "TMS")
    assert a.stream.items.tolist() == b.stream.items.tolist()
    assert a.pair == b.pair
    assert a.matching["checks"] == b.matching["checks"]


def test_different_seeds_change_event_assignment():
    a = generate_controlled(7, "TMS")
    b = generate_controlled(8, "TMS")
    assert (a.pair.target, a.pair.decoy) != (b.pair.target, b.pair.decoy)


@pytest.mark.parametrize("arm", ARMS)
def test_all_arms_pass_balance_report(arm):
    result = generate_controlled(7, arm)
    checks = result.matching["checks"]
    assert result.matching["passed"], result.matching
    assert checks["frequency_equal"]
    assert checks["distance_within_tol"]
    assert checks["degree_within_tol"]
    assert checks["path_equal"]
    assert checks["both_in_pool"]


def test_lpc_swaps_labels_but_not_items():
    tms = generate_controlled(7, "TMS")
    lpc = generate_controlled(7, "LPC")
    assert tms.stream.items.tolist() == lpc.stream.items.tolist()
    assert lpc.stream.probes[0].targets == [lpc.pair.decoy]
    assert lpc.stream.decoy_probes[0].targets == [lpc.pair.target]


@pytest.mark.parametrize("seed", [1000, 10000, 10999, -1])
def test_confirmation_and_out_of_range_seeds_are_rejected(seed):
    with pytest.raises(ValueError, match="DEV seeds 0-999"):
        generate_controlled(seed, "TMS")


def test_invalid_arm_is_rejected():
    with pytest.raises(ValueError, match="arm must be"):
        generate_controlled(7, "NOT_AN_ARM")


def test_raw_schema_matches_b02_inputs():
    raw = generate_controlled(7, "TMS").as_raw()
    for key in ("schema_version", "condition", "items", "occurrences_after_overwrites",
                "truth_edges", "bridged", "decoys", "vocab", "truth_probes",
                "decoy_probes", "meta"):
        assert key in raw
    assert raw["schema_version"] == "dev-stream-v1"
    assert raw["meta"]["arm"] == "TMS"
    assert raw["meta"]["pairs"][0]["matched_group"].startswith("b01_")
    assert raw["meta"]["attempts"] >= 1


def test_stream_is_not_saved_and_metadata_says_dev_only():
    result = generate_controlled(7, "GIN")
    assert result.metadata["dev_only"] is True
    assert result.metadata["confirmation_seed_forbidden"] is True


def test_multiple_pairs_have_disjoint_slots_and_probe_times():
    result = generate_controlled(7, "TMS", n_pairs=3)
    validate_stream(result.stream)
    assert len(result.pairs) == 3
    assert len(result.matchings) == 3
    assert all(m["passed"] for m in result.matchings)
    times = [p.probe_t for p in result.pairs]
    assert len(set(times)) == len(times)
    token_ids = [p.target for p in result.pairs] + [p.decoy for p in result.pairs]
    assert len(set(token_ids)) == len(token_ids)
    assert result.attempts >= 1
    assert result.rejected == []


def test_condition_and_arm_must_agree():
    good = generate_controlled(7, "GIN", condition="GIN")
    assert good.condition == "GIN"
    with pytest.raises(ValueError, match="requires arm"):
        generate_controlled(7, "TMS", condition="GIN")


@pytest.mark.parametrize("fault, expected_check", [
    ("distance", "distance_within_tol"),
    ("degree", "degree_within_tol"),
    ("weight", "weight_close"),
    ("not_far", "both_far"),
])
def test_injected_fault_is_rejected_with_expected_check(fault, expected_check):
    with pytest.raises(GenerationError) as excinfo:
        generate_controlled(7, "TMS", fault_mode=fault, max_attempts=2)
    failed = excinfo.value.rejected[0]["failed_checks"][0]
    assert failed[expected_check] is False
    baseline = generate_controlled(7, "TMS", fault_mode="none")
    assert baseline.matching["checks"][expected_check] is True


def test_max_attempts_reports_failure_instead_of_silent_accept(monkeypatch):
    import ivrc_next.controlled_generator as cg
    original = cg._matching_report

    def always_fail(*args, **kwargs):
        report = original(*args, **kwargs)
        report["checks"] = {k: False for k in report["checks"]}
        report["passed"] = False
        return report

    monkeypatch.setattr(cg, "_matching_report", always_fail)
    with pytest.raises(ValueError, match="no pair set passed"):
        cg.generate_controlled(7, "TMS", max_attempts=2)
