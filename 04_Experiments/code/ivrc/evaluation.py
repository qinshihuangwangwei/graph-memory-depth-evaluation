"""End-to-end evaluation of one stream (mechanism + baselines)."""

from __future__ import annotations

import numpy as np

from . import baselines
from .config import MechConfig
from .generator import Stream
from .mechanism import activate, activity_trace, build_graph
from .metrics import Aggregate, evaluate

DEFAULT_METHODS = ("mechanism", "recency", "frequency", "one_hop", "random",
                   "bm25", "ppr", "ppmi_svd", "oracle")


def probe_targets(stream: Stream) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for p in stream.probes:
        out.setdefault(p.t, []).extend(p.targets)
    for p in stream.decoy_probes:
        out.setdefault(p.t, []).extend(p.targets)
    return out


def run_stream(stream: Stream, mech_cfg: MechConfig, seed: int = 0,
               methods: tuple[str, ...] = DEFAULT_METHODS) -> dict:
    rng = np.random.default_rng(seed)
    times = sorted({p.t for p in stream.probes} | {p.t for p in stream.decoy_probes})
    targets_at = probe_targets(stream)

    outputs: dict[str, dict[int, list[tuple[int, float]]]] = {
        m: {} for m in methods
    }
    fired: dict[int, bool] = {}
    zvals: dict[int, float] = {}
    thetas: dict[int, float] = {}

    for t in times:
        res = activate(stream.items, t, mech_cfg, seed=seed * 1000 + t)
        fired[t] = res["fired"]
        zvals[t] = res["z"]
        thetas[t] = res["theta"]
        outputs["mechanism"][t] = res["topk"]

        graph = build_graph(stream.items[:t], mech_cfg.window, mech_cfg.gamma)
        trace = activity_trace(stream.items[:t], t, mech_cfg.h, mech_cfg.beta)

        if "recency" in methods:
            outputs["recency"][t] = baselines.recency(stream.items, t, mech_cfg.k)
        if "frequency" in methods:
            outputs["frequency"][t] = baselines.frequency(stream.items, t, mech_cfg.k)
        if "one_hop" in methods:
            outputs["one_hop"][t] = baselines.one_hop(graph, trace, mech_cfg.k)
        if "random" in methods:
            outputs["random"][t] = baselines.random_baseline(stream.items, t,
                                                             mech_cfg.k, rng)
        if "bm25" in methods:
            outputs["bm25"][t] = baselines.bm25(stream.items, t, stream.vocab,
                                               mech_cfg.k)
        if "ppr" in methods:
            try:
                outputs["ppr"][t] = baselines.ppr(graph, trace, mech_cfg.k)
            except Exception:  # pragma: no cover - optional dependency behaviour
                outputs["ppr"][t] = []
        if "ppmi_svd" in methods:
            try:
                outputs["ppmi_svd"][t] = baselines.ppmi_svd(
                    stream.items, t, mech_cfg.window, trace, mech_cfg.k, dim=30)
            except Exception:  # pragma: no cover
                outputs["ppmi_svd"][t] = []
        if "oracle" in methods:
            outputs["oracle"][t] = baselines.oracle(targets_at.get(t, []), mech_cfg.k)

    aggs: dict[str, Aggregate] = {}
    for m in methods:
        if m == "mechanism":
            aggs[m] = evaluate(stream, outputs[m], k=mech_cfg.k,
                               far_frac=0.7, fired=fired, z=zvals, theta=thetas)
        else:
            aggs[m] = evaluate(stream, outputs[m], k=mech_cfg.k, far_frac=0.7)
    return {"outputs": outputs, "aggregates": aggs,
            "fired": fired, "z": zvals, "theta": thetas,
            "n_probes": len(stream.probes), "n_decoy_probes": len(stream.decoy_probes)}
