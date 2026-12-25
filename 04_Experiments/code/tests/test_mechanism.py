"""Mechanism tests (toy streams, no null calibration needed)."""
import numpy as np

from ivrc.mechanism import (
    activity_trace, build_graph, derive_diffusion_params, diffusion,
    trigger_threshold,
)

FILLER = 500_000
B1, B2 = 1001, 1002


def _toy_items(connected: bool) -> np.ndarray:
    """Two chained bridge events make event 0 reachable from the trace.

    Layout (T=52):
        0 at 5; B1 at 7 and 40; B2 at 41 and 46; future item 1 at 49.
    Probe t=49 (prefix 0..48), trace h=6 covers 43..48 so B2@46 is active.
    Path:  trace B2 -> B1 -> event 0  (2 hops).
    Broken: the near-0 B1 occurrence is replaced by a filler; B1 then sits only
    at 40, more than L*w=15 positions away from event 0, so 3 hops cannot reach it.
    """
    items = np.array([FILLER + i for i in range(52)], dtype=np.int64)
    items[5] = 0
    items[7] = B1 if connected else FILLER + 7
    items[40] = B1
    items[41] = B2
    items[46] = B2
    items[49] = 1
    return items


def test_graph_contains_path_when_connected():
    graph = build_graph(_toy_items(True)[:49], window=5, gamma=0.9)
    assert B1 in graph.adj[0]          # 0 -- B1 (near 0)
    assert B2 in graph.adj[B1]         # B1 -- B2 (mid)


def test_diffusion_reaches_distant_event_and_fails_when_broken():
    for connected, expect in ((True, True), (False, False)):
        items = _toy_items(connected)[:49]
        graph = build_graph(items, window=5, gamma=0.9)
        trace = activity_trace(items, len(items), h=6, beta=0.8)
        assert B2 in trace
        scores = diffusion(graph.adj, trace, L=3, lam=0.5, dbar=graph.dbar)
        reached = scores.get(0, 0.0) > 0
        assert reached is expect, (connected, scores.get(0), trace)


def test_derived_params_are_valid():
    graph = build_graph(_toy_items(True)[:49], window=5, gamma=0.9)
    from ivrc.config import MechConfig
    L, lam = derive_diffusion_params(graph, MechConfig())
    assert 1 <= L <= 6
    assert 0.0 < lam <= 3.0


def test_trigger_statistic_is_nonnegative():
    items = _toy_items(True)[:49]
    graph = build_graph(items, window=5, gamma=0.9)
    trace = activity_trace(items, len(items), h=6, beta=0.8)
    from ivrc.config import MechConfig
    z, theta = trigger_threshold(graph, trace, MechConfig(null_B=3), seed=0)
    assert z >= 0.0
    assert theta >= 0.0
