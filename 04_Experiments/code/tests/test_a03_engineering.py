"""A03 diagnostics: stream validation, strict DEV replay, runner name checks."""
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ivrc.generator import Probe, Stream
from ivrc_next import evaluation as ev
from ivrc_next.replay import replay_saved_stream
from ivrc_next.validation import load_dev_stream, validate_stream

ROOT = Path(__file__).resolve().parents[2]
SAVED_RUN = ROOT / "code/tests/fixtures/dev_common_pool_smoke"


def toy():
    items = np.array([10, 30, 10, 40, 40, 30, 50, 99], dtype=np.int64)
    occ = {int(tok): np.where(items == tok)[0].tolist() for tok in set(items)}
    return Stream("TOY", items, [], occ, [(10, 99)], [], [(40, 99)],
                  {int(tok): f"token{tok}" for tok in set(items)},
                  [Probe(7, 99, [10], {10: 5})],
                  [Probe(7, 99, [40], {40: 3}, True)])


def raw_from(stream: Stream) -> dict:
    return {
        "schema_version": "dev-stream-v1",
        "condition": stream.condition,
        "items": [int(x) for x in stream.items],
        "positions_before_overwrites": stream.pos,
        "occurrences_after_overwrites": {str(k): v for k, v in stream.occurrences.items()},
        "truth_edges": [list(e) for e in stream.truth_edges],
        "bridged": [list(e) for e in stream.bridged],
        "decoys": [list(e) for e in stream.decoys],
        "vocab": {str(k): v for k, v in stream.vocab.items()},
        "truth_probes": [asdict(p) for p in stream.probes],
        "decoy_probes": [asdict(p) for p in stream.decoy_probes],
        "meta": {"seed": 0, "n_events": 3},
    }


def test_validate_stream_accepts_toy():
    validate_stream(toy())


def test_validate_rejects_duplicate_probe_times():
    s = toy()
    s.probes.append(Probe(7, 99, [30], {30: 2}))
    with pytest.raises(ValueError, match="duplicate"):
        validate_stream(s)


def test_validate_rejects_future_event_mismatch():
    s = toy()
    s.probes[0].future_event = 30
    with pytest.raises(ValueError, match="future_event"):
        validate_stream(s)


def test_validate_rejects_target_not_in_prefix():
    s = toy()
    s.probes[0].targets = [99]
    s.probes[0].distances = {99: 0}
    with pytest.raises(ValueError, match="target"):
        validate_stream(s)


def test_validate_rejects_overlapping_truth_and_decoy_labels():
    s = toy()
    s.decoy_probes[0].targets = [10]
    s.decoy_probes[0].distances = {10: 5}
    with pytest.raises(ValueError, match="overlap"):
        validate_stream(s)


def test_validate_rejects_items_occurrence_mismatch():
    s = toy()
    s.occurrences = {k: v[:] for k, v in s.occurrences.items()}
    s.occurrences[10] = [0]
    with pytest.raises(ValueError, match="occurrences"):
        validate_stream(s)


def test_validate_rejects_unsorted_occurrences():
    s = toy()
    s.occurrences = {k: v[:] for k, v in s.occurrences.items()}
    s.occurrences[40] = [4, 3]
    with pytest.raises(ValueError, match="occurrence"):
        validate_stream(s)


def test_loader_roundtrip_and_hash(tmp_path):
    raw = raw_from(toy())
    path = tmp_path / "toy_stream.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_dev_stream(path)
    assert loaded.condition == "TOY"
    assert loaded.items.tolist() == toy().items.tolist()
    assert [p.t for p in loaded.probes] == [7]
    from ivrc_next.validation import sha256_file
    with pytest.raises(ValueError, match="hash mismatch"):
        load_dev_stream(path, expected_sha256="0" * 64)
    assert sha256_file(path)


def test_loader_rejects_bad_schema_and_missing_keys(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"schema_version": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_dev_stream(path)
    raw = raw_from(toy())
    del raw["occurrences_after_overwrites"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="missing raw-stream field"):
        load_dev_stream(path)


def test_replay_saved_dev_smoke_matches_saved_evaluation():
    raw_files = sorted(SAVED_RUN.glob("*_stream.json"))
    assert raw_files, "saved DEV smoke stream artifacts are required"
    raw = raw_files[0]
    evaluation = raw.with_name(raw.name.replace("_stream.json", "_evaluation.json"))
    result = replay_saved_stream(raw, evaluation)
    assert result["comparison"]["status"] in (
        "match", "match_with_environment_sensitive_methods"), result["comparison"]
    assert result["comparison"]["mismatched_keys"] == []
    assert result["replay"]["status"] in ("dev_only", "incomplete")
    if result["comparison"]["status"].endswith("environment_sensitive_methods"):
        assert "ppmi_svd" in result["comparison"]["environment_sensitive_methods"]


def test_runner_rejects_windows_reserved_name_before_directory(monkeypatch, tmp_path):
    path = ROOT / "code/scripts/run_development_protocol.py"
    spec = importlib.util.spec_from_file_location("dev_runner_a03", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(mod, "make_stream", lambda *args: pytest.fail("generator must not run"))
    with pytest.raises(SystemExit):
        mod.main(["--name", "CON"])
    assert not (tmp_path / "runs").exists()


def test_runner_rejects_duplicate_condition_before_generation(monkeypatch, tmp_path):
    path = ROOT / "code/scripts/run_development_protocol.py"
    spec = importlib.util.spec_from_file_location("dev_runner_dup", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(mod, "make_stream", lambda *args: pytest.fail("generator must not run"))
    with pytest.raises(SystemExit):
        mod.main(["--name", "ok", "--conditions", "NULL", "NULL"])
    assert not (tmp_path / "runs").exists()
