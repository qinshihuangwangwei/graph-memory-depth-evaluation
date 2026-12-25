"""Common-pool, probe-time development evaluation. No significance verdicts.

Frozen ivrc functions supply the graph, trace and P diffusion. Baseline adapters
score before filtering, so filtering a historical top-k never truncates the pool.
Truth labels are used only by metrics, diagnostic oracles and saved audit logs.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, field
import math
from typing import Callable

import numpy as np

from ivrc.config import MechConfig
from ivrc.generator import Stream
from ivrc.mechanism import (Graph, activity_trace, build_graph,
                            derive_diffusion_params, diffusion, last_occurrence)

from .validation import validate_stream

VERSION = "common-pool-dev-v1"
METHODS = ("mechanism_p", "one_step_p", "ppr", "ppmi_svd", "recency",
           "frequency", "bm25", "random", "relevance_oracle", "decoy_hit_ceiling")


@dataclass(frozen=True)
class Protocol:
    mech: MechConfig = field(default_factory=lambda: MechConfig(activation="always", null_B=0))
    far_frac: float = 0.7
    ppr_alpha: float = 0.85
    svd_dim: int = 30

    def __post_init__(self):
        c = self.mech
        if c.activation != "always" or c.null_B != 0 or c.scoring != "sum":
            raise ValueError("Development main protocol requires ungated P sum diffusion")
        if c.k < 1 or c.h < 1 or c.h_ref < 0 or c.window < 1 or c.L < 1 or c.target_mu <= 0:
            raise ValueError("Invalid mechanism parameters")
        if not (0 < c.beta <= 1 and 0 < c.gamma <= 1):
            raise ValueError("Trace/edge decays must be in (0,1]")
        if not (0 < self.far_frac < 1 and 0 < self.ppr_alpha < 1) or self.svd_dim < 1:
            raise ValueError("Invalid evaluation parameters")


def eligible_pool(prefix, cfg: MechConfig):
    """Common output qualification; far distance is a metric filter, not pool selection."""
    t = len(prefix)
    last = last_occurrence(prefix, t)
    trace = activity_trace(prefix, t, cfg.h, cfg.beta)
    return sorted(tok for tok, pos in last.items()
                  if tok not in trace and t - 1 - pos >= cfg.h_ref)


def rank_scores(scores, pool):
    ranked = []
    for tok in pool:
        val = float(scores.get(tok, 0.))
        if not math.isfinite(val):
            raise ValueError(f"Nonfinite score for node {tok}")
        if val > 0:
            ranked.append([int(tok), val])
    # This explicit tie rule is new and is not retroactive to frozen rankings.
    return sorted(ranked, key=lambda row: (-row[1], row[0]))


def transition(graph: Graph):
    nodes = sorted(graph.nodes)
    W = np.array([[graph.adj[u].get(v, 0.) for v in nodes] for u in nodes], dtype=float)
    if not nodes:
        return nodes, np.zeros((0, 0)), np.zeros((0, 0))
    totals = W.sum(axis=1, keepdims=True)
    P = np.divide(W, totals, out=np.zeros_like(W), where=totals > 0)
    return nodes, W, P


def ppr_scores(graph, trace, alpha):
    nodes, _, P = transition(graph)
    if not nodes or not trace:
        return {}
    personal = np.array([trace.get(tok, 0.) for tok in nodes], dtype=float)
    personal /= personal.sum()
    P[P.sum(axis=1) == 0] = personal
    # Same weighted P/restart definition; deterministic dense solve, not an
    # unlogged fallback from a failed NetworkX/SciPy installation.
    A = np.eye(len(nodes)) - alpha * P.T
    rhs = (1 - alpha) * personal
    x = np.linalg.solve(A, rhs)
    if not np.isfinite(x).all() or x.min() < -1e-12 or not np.allclose(A @ x, rhs, atol=1e-10):
        raise ValueError("Invalid PPR linear-system solution")
    return dict(zip(nodes, np.maximum(x, 0.)))


def ppmi_scores(graph, trace, dim):
    nodes, C, _ = transition(graph)
    if len(nodes) < 3 or C.sum() <= 0 or not trace:
        return {}
    denom = C.sum(axis=1, keepdims=True) @ C.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((C * C.sum()) / (denom + 1e-12) + 1e-12)
    ppm = np.maximum(pmi, 0.)
    U, S, _ = np.linalg.svd(ppm, full_matrices=False)
    emb = U[:, :dim] * np.sqrt(S[:dim])
    weights = np.array([trace.get(tok, 0.) for tok in nodes])
    query = weights @ emb / weights.sum()
    qnorm = np.linalg.norm(query)
    if qnorm == 0:
        return {}
    sims = emb @ query / (np.linalg.norm(emb, axis=1) * qnorm + 1e-12)
    return dict(zip(nodes, sims))


def bm25_scores(prefix, trace, vocab):
    docs = {int(tok): vocab.get(int(tok), f"tok{int(tok)}").split() for tok in set(prefix)}
    if not docs or not trace:
        return {}
    query = [word for tok in sorted(trace) for word in docs[tok]]
    df = Counter(word for doc in docs.values() for word in set(doc))
    avgdl = sum(map(len, docs.values())) / len(docs)
    if avgdl == 0:
        return {}
    scores = {}
    for tok, doc in docs.items():
        counts = Counter(doc)
        score = 0.
        for word in query:
            f = counts[word]
            if f:
                idf = math.log(1 + (len(docs) - df[word] + .5) / (df[word] + .5))
                score += idf * f * 2.5 / (f + 1.5 * (.25 + .75 * len(doc) / avgdl))
        scores[tok] = score
    return scores


def shortest_hops(graph, trace):
    dist = {tok: 0 for tok in trace}
    queue = deque(sorted(trace))
    while queue:
        u = queue.popleft()
        for v in sorted(graph.adj.get(u, {})):
            if v not in dist and graph.adj[u][v] > 0:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def probe_metrics(topk, targets, decoys, far_targets, far_decoys, k):
    top = {row[0] for row in topk}
    def recall(labels):
        return len(top & labels) / len(labels) if labels else None
    return {"recall": recall(targets), "far_recall": recall(far_targets),
            "target_precision_budget": len(top & targets) / k,
            "decoy_precision_budget": len(top & decoys) / k,
            "far_decoy_recall": recall(far_decoys)}


def run_probe(stream: Stream, t: int, protocol: Protocol, seed: int,
              scorers: dict[str, Callable] | None = None):
    if not 0 <= t < stream.T:
        raise ValueError("Probe must precede an actual future event")
    cfg = protocol.mech
    prefix = stream.items[:t]
    graph = build_graph(prefix, cfg.window, cfg.gamma)
    trace = activity_trace(prefix, t, cfg.h, cfg.beta)
    pool = eligible_pool(prefix, cfg)
    last = last_occurrence(prefix, t)
    distances = {tok: t - pos for tok, pos in last.items()}
    L, lam = derive_diffusion_params(graph, cfg)
    # Separate label privileges: no union is passed to either oracle.
    raw_targets = {a for p in stream.probes if p.t == t for a in p.targets}
    raw_decoys = {a for p in stream.decoy_probes if p.t == t for a in p.targets}
    if raw_targets & raw_decoys:
        raise ValueError(f"target and decoy labels overlap at probe t={t}")
    targets, decoys = raw_targets & set(pool), raw_decoys & set(pool)
    tau = protocol.far_frac * stream.T
    far_targets = {a for a in targets if distances[a] > tau}
    far_decoys = {a for a in decoys if distances[a] > tau}
    rng = np.random.default_rng(np.random.SeedSequence([seed, t]))

    def random_scores():
        ordered = rng.permutation(pool).tolist()
        return {tok: len(ordered) - rank for rank, tok in enumerate(ordered)}

    default = {
        "mechanism_p": lambda: diffusion(graph.adj, trace, L, lam, graph.dbar, normalized=True),
        "one_step_p": lambda: diffusion(graph.adj, trace, 1, lam, graph.dbar, normalized=True),
        "ppr": lambda: ppr_scores(graph, trace, protocol.ppr_alpha),
        "ppmi_svd": lambda: ppmi_scores(graph, trace, protocol.svd_dim),
        "recency": lambda: {tok: 1 / (t - last[tok]) for tok in pool},
        "frequency": lambda: dict(Counter(map(int, prefix))),
        "bm25": lambda: bm25_scores(prefix, trace, stream.vocab),
        "random": random_scores,
        "relevance_oracle": lambda: {tok: 1. for tok in targets},
        "decoy_hit_ceiling": lambda: {tok: 1. for tok in decoys},
    }
    results = {}
    for method, score in (default if scorers is None else scorers).items():
        try:
            scores = score()
            ranking = rank_scores(scores, pool)
            topk = ranking[:cfg.k]
            results[method] = {
                "status": "ok" if topk else "empty", "error": None,
                "scores_eligible": [[tok, float(scores.get(tok, 0.))] for tok in pool],
                "ranking_positive": ranking, "topk": topk,
                "metrics": probe_metrics(topk, targets, decoys, far_targets, far_decoys, cfg.k),
            }
        except Exception as exc:
            # Failures remain distinguishable from valid empty outputs. No metrics
            # are computed for a failed method and the run status must be incomplete.
            results[method] = {"status": "error", "error": {"type": type(exc).__name__, "message": str(exc)},
                               "scores_eligible": None, "ranking_positive": None,
                               "topk": None, "metrics": None}

    hops = shortest_hops(graph, trace)
    def diagnostics(labels):
        return [{"node": tok, "last_position": last.get(tok), "distance": distances.get(tok),
                 "eligible": tok in pool, "hops_from_trace": hops.get(tok),
                 "within_L": tok in hops and hops[tok] <= L} for tok in sorted(labels)]
    return {"t": t, "observed_prefix_length": t, "future_event": int(stream.items[t]),
            "pool": pool, "trace": [[tok, trace[tok]] for tok in sorted(trace)],
            "graph_edges": [[u, v, float(w)] for u in sorted(graph.adj)
                            for v, w in sorted(graph.adj[u].items()) if u < v],
            "L": L, "lambda": lam, "far_threshold": tau,
            "labels": {"targets_raw": sorted(raw_targets), "decoys_raw": sorted(raw_decoys),
                       "targets_eligible": sorted(targets), "decoys_eligible": sorted(decoys),
                       "far_targets": sorted(far_targets), "far_decoys": sorted(far_decoys)},
            "target_diagnostics": diagnostics(raw_targets), "decoy_diagnostics": diagnostics(raw_decoys),
            "H2": {"status": "needs_input", "reason": "No approved target-decoy matching evidence supplied; not inferred from shared time"},
            "methods": results}


def run_stream(stream: Stream, protocol: Protocol, seed: int):
    validate_stream(stream)
    times = sorted({p.t for p in stream.probes} | {p.t for p in stream.decoy_probes})
    if not times:
        raise ValueError("stream has no probes")
    probes = [run_probe(stream, t, protocol, seed) for t in times]
    failures = {m: sum(p["methods"][m]["status"] == "error" for p in probes) for m in METHODS}
    empty = {m: sum(p["methods"][m]["status"] == "empty" for p in probes) for m in METHODS}
    return {"protocol": VERSION, "config": asdict(protocol),
            "status": "incomplete" if any(failures.values()) else "dev_only",
            "failure_counts": failures, "empty_counts": empty, "n_probes": len(probes),
            "summary_policy": "No pooled score or hypothesis verdict while matching and analysis plan are incomplete",
            "probes": probes}


def declared_selectivity(topk, targets, decoys, pool, *, evidence_id: str):
    """Arithmetic for externally matched, same-probe labels, not a matching test.

    This helper never decides that matching is adequate and is not used by the
    legacy-generator dev runner to produce an H2 verdict.
    """
    T, D, E = set(targets), set(decoys), set(pool)
    ids = [int(row[0]) for row in topk]
    if not evidence_id.strip() or not T or not D or T & D:
        raise ValueError("Require nonempty disjoint declared matches and an evidence reference")
    if not (T | D).issubset(E) or not set(ids).issubset(E) or len(ids) != len(set(ids)):
        raise ValueError("Labels/unique outputs must belong to the shared pool")
    delta = len(set(ids) & T) / len(T) - len(set(ids) & D) / len(D)
    return {"delta_select": delta, "evidence_id": evidence_id,
            "status": "arithmetic_only_on_declared_matches", "H2_verdict": None}
