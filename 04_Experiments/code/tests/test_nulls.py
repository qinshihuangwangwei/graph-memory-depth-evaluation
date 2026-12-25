"""Null-model tests (structure preserved, topology randomized)."""
import numpy as np

from ivrc.mechanism import build_graph
from ivrc.nulls import configuration_model, label_permutation, markov_surrogate


def _graph():
    rng = np.random.default_rng(0)
    items = rng.integers(0, 20, size=120).astype(np.int64)
    return build_graph(items, window=3, gamma=0.9)


def test_configuration_model_preserves_degree_sequence():
    g = _graph()
    deg_before = sorted(len(v) for v in g.adj.values())
    rand = configuration_model(g.adj, seed=1, swaps_per_edge=5)
    deg_after = sorted(len(v) for v in rand.values())
    assert deg_before == deg_after
    assert set(rand.keys()) == set(g.adj.keys())


def test_configuration_model_changes_edges():
    g = _graph()
    before = {frozenset((u, v)) for u, nbrs in g.adj.items() for v in nbrs}
    rand = configuration_model(g.adj, seed=2, swaps_per_edge=10)
    after = {frozenset((u, v)) for u, nbrs in rand.items() for v in nbrs}
    assert before != after


def test_label_permutation_preserves_edge_count():
    g = _graph()
    perm = label_permutation(g.adj, seed=3)
    n_before = sum(len(n) for n in g.adj.values()) // 2
    n_after = sum(len(n) for n in perm.values()) // 2
    assert n_before == n_after


def test_markov_surrogate_preserves_length_and_vocabulary():
    items = np.array([0, 1, 2, 0, 1, 2, 1, 0, 2, 1, 0], dtype=np.int64)
    sur = markov_surrogate(items, seed=4)
    assert len(sur) == len(items)
    assert set(np.unique(sur)) <= set(np.unique(items))
