"""Generator tests (design invariants)."""
import numpy as np

from ivrc.config import Config
from ivrc.generator import make_stream, matching_report


def test_stream_shape_and_positions():
    cfg = Config.smoke("SIGNAL+", seed=0)
    s = make_stream(cfg.gen, "SIGNAL+", 0)
    assert s.T > 0 and s.T % cfg.gen.n_clusters == 0
    assert len(s.pos) == cfg.gen.n_events
    assert len(set(s.pos)) == len(s.pos)
    for e in range(cfg.gen.n_events):
        assert e in s.occurrences and len(s.occurrences[e]) >= 1
        for p in s.occurrences[e]:
            assert int(s.items[p]) == e


def test_truth_edges_are_forward_and_probes_exist():
    cfg = Config.smoke("SIGNAL+", seed=0)
    s = make_stream(cfg.gen, "SIGNAL+", 0)
    assert len(s.truth_edges) > 0
    for a, b in s.truth_edges:
        assert s.pos[a] < s.pos[b]
    assert len(s.probes) > 0
    for p in s.probes:
        for a in p.targets:
            assert s.pos[a] < p.t


def test_condition_semantics():
    cfg = Config.smoke()
    null = make_stream(cfg.gen, "NULL", seed=1)
    sig = make_stream(cfg.gen, "SIGNAL+", seed=1)
    dec = make_stream(cfg.gen, "DECOY", seed=1)
    assert null.meta["n_bridges"] == 0
    assert sig.meta["n_bridges"] > 0
    assert dec.meta["n_decoys"] > 0
    assert sig.meta["n_truth_edges"] == null.meta["n_truth_edges"]


def test_matching_report_is_finite():
    cfg = Config.smoke()
    s1 = make_stream(cfg.gen, "SIGNAL+", seed=2)
    s2 = make_stream(cfg.gen, "NULL", seed=2)
    rep = matching_report(s1, s2)
    assert rep["len_diff"] == 0
    assert 0.0 <= rep["unigram_tv"] <= 1.0
    assert np.isfinite(rep["bigram_tv"])
