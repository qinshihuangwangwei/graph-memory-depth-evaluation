"""The minimal passive-activation mechanism (manuscript Section 4)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import MechConfig
from .nulls import configuration_model


@dataclass
class Graph:
    adj: dict[int, dict[int, float]]     # symmetric weighted adjacency
    nodes: list[int]

    @property
    def n_edges(self) -> int:
        return sum(len(v) for v in self.adj.values()) // 2

    def degrees(self) -> np.ndarray:
        return np.array([len(self.adj[n]) for n in self.nodes], dtype=float)

    @property
    def dbar(self) -> float:
        d = self.degrees()
        return float(d.mean()) if len(d) else 0.0

    def excess_degree(self) -> float:
        d = self.degrees()
        if len(d) == 0 or d.mean() == 0:
            return 1.0
        return float((d * (d - 1)).mean() / d.mean())


def build_graph(items: np.ndarray, window: int, gamma: float) -> Graph:
    """Co-occurrence graph over a stream prefix.

    Edge weights sum gamma^(s-1) over co-occurrences at lag s <= window.
    The representation is symmetric (the undirected co-occurrence graph).
    """
    adj: dict[int, dict[int, float]] = {}
    seq = [int(x) for x in items]
    T = len(seq)
    for t in range(T):
        u = seq[t]
        adj.setdefault(u, {})
        for s in range(1, window + 1):
            if t + s >= T:
                break
            v = seq[t + s]
            if v == u:
                continue
            adj.setdefault(v, {})
            wt = gamma ** (s - 1)
            adj[u][v] = adj[u].get(v, 0.0) + wt
            adj[v][u] = adj[v].get(u, 0.0) + wt
    return Graph(adj=adj, nodes=list(adj.keys()))


def activity_trace(items: np.ndarray, t: int, h: int, beta: float) -> dict[int, float]:
    """Causal activity trace over the last h items before time t."""
    seq = [int(x) for x in items[:t]]
    last: dict[int, int] = {}
    for i, x in enumerate(seq):
        last[x] = i
    trace: dict[int, float] = {}
    for tok, i in last.items():
        gap = len(seq) - 1 - i
        if gap < h:
            trace[tok] = beta ** gap
    return trace


def components(adj: dict[int, dict[int, float]], nodes: list[int]) -> list[set[int]]:
    parent = {n: n for n in nodes}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u in nodes:
        for v in adj.get(u, {}):
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[rv] = ru
    groups: dict[int, set[int]] = {}
    for n in nodes:
        groups.setdefault(find(n), set()).add(n)
    return list(groups.values())


def dormant_components(adj: dict[int, dict[int, float]], nodes: list[int],
                       trace: dict[int, float]) -> list[set[int]]:
    """Dormant regions = graph communities with no node in the activity trace.

    Connected components alone are unusable here: in a dense stream the graph
    is typically one connected component (bridge events merge episodes), so a
    connected component rarely has no active node and the boundary dC is empty.
    We therefore use weighted modularity communities (episode-like clusters) as
    the operational definition of a region; dC is the set of edges from active
    nodes into C.  This is documented in the prereg changelog (v0.93).
    """
    import networkx as nx
    from networkx.algorithms.community import greedy_modularity_communities

    G = nx.Graph()
    for u in nodes:
        G.add_node(u)
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            if u < v:
                G.add_edge(u, v, weight=float(w))
    if G.number_of_edges() == 0:
        return []
    try:
        comms = greedy_modularity_communities(G, weight="weight")
    except Exception:
        return [set(nodes)] if nodes and not (set(nodes) & set(trace)) else []
    return [set(c) for c in comms if not (set(c) & set(trace))]


def boundary_stat(adj: dict[int, dict[int, float]], trace: dict[int, float],
                  comp: set[int]) -> float:
    """Mean normalized boundary strength z_t(C) (manuscript Eq. in Section 4.3)."""
    z = 0.0
    n_boundary = 0
    for u, val in trace.items():
        nbrs = adj.get(u, {})
        total = sum(nbrs.values())
        if total <= 0:
            continue
        for v, w in nbrs.items():
            if v in comp:
                z += val * (w / total)
                n_boundary += 1
    return z / n_boundary if n_boundary else 0.0


def derive_diffusion_params(graph: Graph, cfg: MechConfig) -> tuple[int, float]:
    """Lambda from the branching-process criterion; L from the survival threshold."""
    dbar = graph.dbar
    if dbar <= 0:
        return 1, 0.5
    delta = graph.excess_degree()
    if delta <= 0:
        return max(1, min(6, cfg.L)), 0.5
    lam = min(3.0, max(0.05, cfg.target_mu * dbar / delta))
    mu = lam * delta / dbar if dbar else 0.0
    if mu >= 1.0:
        # supercritical: long-range activation is possible; use the design depth
        return max(1, min(6, cfg.L)), lam
    # subcritical: choose L so that the expected mass at depth L is below epsilon
    L = int(math.ceil(math.log(cfg.epsilon) / math.log(mu)))
    return max(1, min(6, L)), lam


def diffusion(adj: dict[int, dict[int, float]], trace: dict[int, float],
              L: int, lam: float, dbar: float,
              normalized: bool = True) -> dict[int, float]:
    """Bounded spreading activation.

    normalized=True  : row-normalized transition matrix P = D^{-1} A, with
                       per-hop damping lam (PPR-style; hub nodes do not absorb mass).
    normalized=False : raw weighted adjacency with mean-degree normalization
                       a_t(v) = sum_l (lam/dbar)^l ((A^l)^T o_t)(v).
    """
    if dbar <= 0:
        return {}
    scores: dict[int, float] = {}
    v = dict(trace)
    for _ in range(L):
        nv: dict[int, float] = {}
        for u, val in v.items():
            nbrs = adj.get(u, {})
            if not nbrs:
                continue
            if normalized:
                total = sum(nbrs.values())
                if total <= 0:
                    continue
                for nbr, wt in nbrs.items():
                    nv[nbr] = nv.get(nbr, 0.0) + (wt / total) * val
            else:
                for nbr, wt in nbrs.items():
                    nv[nbr] = nv.get(nbr, 0.0) + wt * val
        if normalized:
            v = {k: lam * x for k, x in nv.items()}
        else:
            v = {k: (lam / dbar) * x for k, x in nv.items()}
        for k, x in v.items():
            scores[k] = scores.get(k, 0.0) + x
    return scores


def diffusion_maxpath(adj: dict[int, dict[int, float]], trace: dict[int, float],
                     L: int, lam: float, dbar: float,
                     eta: float = 0.5) -> dict[int, float]:
    """Max-over-paths spreading activation with an intermediate-node penalty.

    raw_0(u) = o_t(u)
    raw_l(v) = max_{u ~ v} raw_{l-1}(u) * lam * A_uv / dbar
    score(v) = max_l raw_l(v) * eta^{l-1}

    Taking the max instead of the sum prevents a node from accumulating mass
    through many redundant paths (bridge/hub competition); eta < 1 penalizes
    every intermediate node on a path.
    """
    if dbar <= 0:
        return {}
    raw = {u: float(v) for u, v in trace.items() if v > 0}
    best: dict[int, float] = {}
    for hop in range(1, L + 1):
        nxt: dict[int, float] = {}
        for u, val in raw.items():
            for v, w in adj.get(u, {}).items():
                if v in trace:
                    continue
                s = val * lam * w / dbar
                if s > nxt.get(v, 0.0):
                    nxt[v] = s
        raw = nxt
        if not raw:
            break
        penalty = eta ** max(0, hop - 1)
        for v, s in raw.items():
            sc = s * penalty
            if sc > best.get(v, 0.0):
                best[v] = sc
    return best


def trigger_threshold(graph: Graph, trace: dict[int, float], cfg: MechConfig,
                      seed: int = 0) -> tuple[float, float]:
    """Return (z_star, theta) where theta is the (1-alpha_FA) quantile of the
    null distribution of the maximum boundary statistic."""
    comps = dormant_components(graph.adj, graph.nodes, trace)
    if not comps:
        return 0.0, float("inf")
    z_star = max(boundary_stat(graph.adj, trace, c) for c in comps)

    null_z: list[float] = []
    for b in range(cfg.null_B):
        null_adj = configuration_model(graph.adj, seed=seed * 100_003 + b)
        null_nodes = list(null_adj.keys())
        null_comps = dormant_components(null_adj, null_nodes, trace)
        if not null_comps:
            null_z.append(0.0)
            continue
        null_z.append(max(boundary_stat(null_adj, trace, c) for c in null_comps))
    theta = float(np.quantile(null_z, 1.0 - cfg.alpha_fa)) if null_z else float("inf")
    return z_star, theta


def last_occurrence(items: np.ndarray, t: int) -> dict[int, int]:
    out: dict[int, int] = {}
    for i in range(t):
        out[int(items[i])] = i
    return out


def activate(items: np.ndarray, t: int, cfg: MechConfig, seed: int = 0) -> dict:
    """Run the mechanism at probe time t on the observed prefix items[:t]."""
    prefix = items[:t]
    graph = build_graph(prefix, cfg.window, cfg.gamma)
    if graph.dbar == 0 or len(graph.nodes) == 0:
        return {"t": t, "fired": False, "z": 0.0, "theta": float("inf"),
                "topk": [], "L": 0, "lam": 0.0, "n_components": 0}

    trace = activity_trace(prefix, len(prefix), cfg.h, cfg.beta)
    L, lam = cfg.L, 0.0
    if cfg.target_mu:
        L, lam = derive_diffusion_params(graph, cfg)
    if cfg.activation == "always":
        # Scheme C: no statistical gate; the mechanism reports activations at
        # every step ("passive" means no query / no task instruction).
        z_star, theta, fired = float("nan"), float("nan"), True
    else:
        z_star, theta = trigger_threshold(graph, trace, cfg, seed=seed)
        fired = z_star > theta
    topk: list[tuple[int, float]] = []
    if fired:
        if cfg.scoring == "maxpath":
            scores = diffusion_maxpath(graph.adj, trace, L, lam, graph.dbar,
                                       eta=cfg.intermediate_penalty)
        else:
            scores = diffusion(graph.adj, trace, L, lam, graph.dbar)
        last = last_occurrence(prefix, len(prefix))
        candidates = []
        for tok, sc in scores.items():
            if tok in trace or sc <= 0:
                continue
            gap = len(prefix) - 1 - last.get(tok, -10 ** 9)
            if gap < cfg.h_ref:
                continue
            candidates.append((tok, sc))
        candidates.sort(key=lambda x: -x[1])
        topk = candidates[:cfg.k]

    return {"t": t, "fired": fired, "z": z_star, "theta": theta,
            "topk": topk, "L": L, "lam": lam,
            "n_components": len(components(graph.adj, graph.nodes))}
