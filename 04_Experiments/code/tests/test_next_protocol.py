"""Protocol diagnostics on toy/DEV inputs; never execute confirmation seeds."""
from dataclasses import replace
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ivrc.config import MechConfig
from ivrc.generator import Probe, Stream
from ivrc.mechanism import Graph, activity_trace, build_graph, diffusion
from ivrc_next import evaluation as ev


def toy():
    items = np.array([10, 30, 10, 40, 40, 30, 50, 99], dtype=np.int64)
    occ = {int(tok): np.where(items == tok)[0].tolist() for tok in set(items)}
    return Stream("TOY", items, [], occ, [(10, 99)], [], [(40, 99)],
                  {int(tok): f"token{tok}" for tok in set(items)},
                  [Probe(7, 99, [10], {10: 5})], [Probe(7, 99, [40], {40: 3}, True)])


def protocol(**kwargs):
    c = MechConfig(window=1, h=1, h_ref=1, k=2, L=3, activation="always", null_B=0)
    return ev.Protocol(mech=replace(c, **kwargs))


def test_common_pool_filters_before_topk_and_oracles_do_not_share_labels():
    stream = toy()
    result = ev.run_probe(stream, 7, protocol(), 0)
    assert result["pool"] == [10, 30, 40]
    for item in result["methods"].values():
        assert item["status"] in ("ok", "empty")
        assert len(item["topk"]) <= 2
        assert all(tok in result["pool"] and score > 0 for tok, score in item["topk"])
    assert result["methods"]["recency"]["topk"][0][0] == 30
    assert [x[0] for x in result["methods"]["relevance_oracle"]["topk"]] == [10]
    assert [x[0] for x in result["methods"]["decoy_hit_ceiling"]["topk"]] == [40]
    assert result["H2"]["status"] == "needs_input"


def test_unseen_future_and_label_changes_do_not_change_nonoracle_scores():
    stream = toy()
    first = ev.run_probe(stream, 7, protocol(), 3)
    changed_items = stream.items.copy()
    changed_items[7] = 777
    changed = replace(stream, items=changed_items,
                      probes=[Probe(7, 777, [40], {40: 3})],
                      decoy_probes=[Probe(7, 777, [10], {10: 5}, True)])
    other = ev.run_probe(changed, 7, protocol(), 3)
    for method in ev.METHODS[:-2]:
        assert first["methods"][method]["scores_eligible"] == other["methods"][method]["scores_eligible"]


def test_one_step_is_same_p_operator_and_same_multiplier():
    stream = toy()
    cfg = protocol()
    result = ev.run_probe(stream, 7, cfg, 0)
    graph = build_graph(stream.items[:7], cfg.mech.window, cfg.mech.gamma)
    trace = activity_trace(stream.items[:7], 7, cfg.mech.h, cfg.mech.beta)
    expected = diffusion(graph.adj, trace, 1, result["lambda"], graph.dbar, normalized=True)
    scores = dict(result["methods"]["one_step_p"]["scores_eligible"])
    assert scores == {node: expected.get(node, 0.) for node in result["pool"]}
    depth_one = ev.run_probe(stream, 7, protocol(L=1), 0)
    assert depth_one["L"] == 1
    assert depth_one["methods"]["mechanism_p"]["ranking_positive"] == depth_one["methods"]["one_step_p"]["ranking_positive"]


def test_ppr_matches_two_node_stationary_solution_and_handles_isolate():
    graph = Graph({0: {1: 2.}, 1: {0: 2.}}, [0, 1])
    scores = ev.ppr_scores(graph, {0: 1.}, .85)
    assert scores[0] == pytest.approx(1 / 1.85)
    assert scores[1] == pytest.approx(.85 / 1.85)
    isolated = Graph({0: {1: 2.}, 1: {0: 2.}, 2: {}}, [0, 1, 2])
    assert ev.ppr_scores(isolated, {2: 1.}, .85) == pytest.approx({0: 0., 1: 0., 2: 1.})


def test_failures_are_not_zeros_and_empty_output_remains_valid(monkeypatch):
    def fail():
        raise RuntimeError("deliberate diagnostic failure")
    result = ev.run_probe(toy(), 7, protocol(), 0,
                          scorers={"empty": lambda: {}, "bad": fail,
                                   "nonfinite": lambda: {10: float("nan")}})
    assert result["methods"]["empty"]["status"] == "empty"
    assert result["methods"]["empty"]["metrics"]["recall"] == 0.
    for method in ("bad", "nonfinite"):
        assert result["methods"][method]["status"] == "error"
        assert result["methods"][method]["metrics"] is None
        assert result["methods"][method]["topk"] is None
    monkeypatch.setattr(ev, "ppr_scores", lambda *args: fail())
    whole = ev.run_stream(toy(), protocol(), 0)
    assert whole["status"] == "incomplete"
    assert whole["failure_counts"]["ppr"] == whole["n_probes"] == 1


def test_shortest_path_log_and_metric_distance_use_executed_prefix():
    result = ev.run_probe(toy(), 7, protocol(), 0)
    target = result["target_diagnostics"][0]
    assert target["node"] == 10 and target["hops_from_trace"] == 2
    assert target["last_position"] == 2 and target["distance"] == 5
    assert result["labels"]["far_targets"] == []  # strict > .7 * 8 = 5.6
    assert all(99 not in row[:2] for row in result["graph_edges"])


def test_selectivity_requires_declared_evidence_and_has_no_hypothesis_verdict():
    got = ev.declared_selectivity([[10, 2.]], [10, 30], [40], [10, 30, 40], evidence_id="toy-only")
    assert got["delta_select"] == .5
    assert got["H2_verdict"] is None
    for T, D, E, ref in [([10], [10], [10], "x"), ([10], [40], [10], "x"),
                         ([10], [40], [10, 40], ""), ([], [40], [40], "x")]:
        with pytest.raises(ValueError):
            ev.declared_selectivity([], T, D, E, evidence_id=ref)


def test_no_pool_and_deterministic_ties_and_random():
    assert ev.rank_scores({30: 1., 10: 1.}, [30, 10]) == [[10, 1.], [30, 1.]]
    a = ev.run_probe(toy(), 7, protocol(), 12)
    b = ev.run_probe(toy(), 7, protocol(), 12)
    assert a == b
    empty = ev.run_probe(toy(), 0, protocol(), 0)
    assert empty["pool"] == []
    assert all(m["status"] == "empty" for m in empty["methods"].values())


def test_protocol_rejects_gate_and_invalid_parameters():
    with pytest.raises(ValueError):
        ev.Protocol(mech=MechConfig())
    with pytest.raises(ValueError):
        protocol(k=0)


def cli_module():
    path = Path(__file__).resolve().parents[1] / "scripts/run_development_protocol.py"
    spec = importlib.util.spec_from_file_location("dev_runner", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("args", [["--seed0", "10000"], ["--seed0", "999", "--streams", "2"],
                                  ["--name", "../freeze"], ["--conditions", "NULL", "NULL"]])
def test_dev_entry_refuses_unsafe_input_before_generation_or_directory(args, monkeypatch, tmp_path):
    mod = cli_module()
    monkeypatch.setattr(mod, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(mod, "make_stream", lambda *args: pytest.fail("generator must not be called"))
    with pytest.raises(SystemExit):
        mod.main(args)
    assert not (tmp_path / "runs").exists()


def test_exclusive_run_directory_refuses_reexecution_before_generation(monkeypatch, tmp_path):
    mod = cli_module()
    out = tmp_path / "runs/already"
    out.mkdir(parents=True)
    monkeypatch.setattr(mod, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(mod, "make_stream", lambda *args: pytest.fail("generator must not be called"))
    with pytest.raises(FileExistsError):
        mod.main(["--name", "already"])
