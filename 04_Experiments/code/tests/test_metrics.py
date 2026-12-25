"""Metric tests (hand-computed toy examples)."""
import numpy as np

from ivrc.generator import Probe, Stream
from ivrc.metrics import evaluate


def _toy_stream() -> Stream:
    items = np.array([FILLER := 500_000 + i for i in range(20)], dtype=np.int64)
    items[2] = 2      # target 2, far past
    items[12] = 1     # target 1, near past
    items[1] = 3      # distractor 3, far past
    probes = [Probe(t=15, future_event=9, targets=[1, 2],
                    distances={1: 3, 2: 13})]
    decoy_probes = [Probe(t=5, future_event=9, targets=[7], distances={7: 4},
                          decoy=True)]
    return Stream(condition="TEST", items=items, pos={}, occurrences={},
                  truth_edges=[], bridged=[], decoys=[],
                  vocab={int(x): f"w{int(x)}" for x in items},
                  probes=probes, decoy_probes=decoy_probes, meta={"T": len(items)})


def test_metrics_hand_computed():
    stream = _toy_stream()
    outputs = {
        15: [(2, 1.0), (1, 0.8), (3, 0.5)],   # far hit, near hit, far non-hit
        5: [(7, 1.0)],                          # decoy probe hit
    }
    agg = evaluate(stream, outputs, k=5, far_frac=0.5).summary()  # tau = 10
    assert abs(agg["rec@k"] - 1.0) < 1e-9          # both targets hit
    assert abs(agg["prec@k"] - 0.4) < 1e-9         # 2 hits / k=5
    assert abs(agg["far_rec@k"] - 1.0) < 1e-9      # far target 2 hit
    assert abs(agg["far_prec"] - 0.5) < 1e-9       # far activations: 2 (hit), 3 (miss)
    assert abs(agg["far_mass+"] - 0.5) < 1e-9      # 1 far hit of 2 hits
    assert abs(agg["decoy_prec"] - 0.2) < 1e-9     # 1 decoy hit / k=5
