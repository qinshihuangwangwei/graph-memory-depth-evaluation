"""Null models used for threshold calibration and structural controls."""

from __future__ import annotations

import random

import numpy as np


def edge_list(adj: dict[int, dict[int, float]]) -> list[tuple[int, int, float]]:
    """Unique undirected edge list from symmetric adjacency."""
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int, float]] = []
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            key = (u, v) if u < v else (v, u)
            if key in seen:
                continue
            seen.add(key)
            out.append((key[0], key[1], float(w)))
    return out


def from_edge_list(nodes: list[int], edges: list[tuple[int, int, float]]
                   ) -> dict[int, dict[int, float]]:
    adj: dict[int, dict[int, float]] = {n: {} for n in nodes}
    for u, v, w in edges:
        if u == v:
            continue
        adj[u][v] = adj[u].get(v, 0.0) + w
        adj[v][u] = adj[v].get(u, 0.0) + w
    return adj


def configuration_model(adj: dict[int, dict[int, float]], seed: int = 0,
                        swaps_per_edge: int = 10) -> dict[int, dict[int, float]]:
    """Degree- and weight-multiset-preserving randomization via double edge swaps."""
    rng = random.Random(seed)
    nodes = list(adj.keys())
    edges = edge_list(adj)
    if len(edges) < 2:
        return {n: dict(nbrs) for n, nbrs in adj.items()}

    occupied = {(u, v) for u, v, _ in edges}
    m = len(edges)
    for _ in range(swaps_per_edge * m):
        i, j = rng.randrange(m), rng.randrange(m)
        if i == j:
            continue
        u, v, w1 = edges[i]
        x, y, w2 = edges[j]
        if len({u, v, x, y}) < 3:      # avoid degenerate swaps
            continue
        # random orientation: (u,x),(v,y) or (u,y),(v,x)
        if rng.random() < 0.5:
            a, b = (u, x), (v, y)
        else:
            a, b = (u, y), (v, x)
        if a[0] == a[1] or b[0] == b[1]:
            continue
        na = (min(a), max(a))
        nb = (min(b), max(b))
        if na == nb or na in occupied or nb in occupied:
            continue
        occupied.discard((min(u, v), max(u, v)))
        occupied.discard((min(x, y), max(x, y)))
        occupied.add(na)
        occupied.add(nb)
        edges[i] = (na[0], na[1], w1)
        edges[j] = (nb[0], nb[1], w2)

    return from_edge_list(nodes, edges)


def label_permutation(adj: dict[int, dict[int, float]], seed: int = 0
                      ) -> dict[int, dict[int, float]]:
    """Node-label permutation: topology fixed, item alignment broken."""
    rng = random.Random(seed)
    nodes = list(adj.keys())
    perm = nodes[:]
    rng.shuffle(perm)
    mapping = dict(zip(nodes, perm))
    out: dict[int, dict[int, float]] = {mapping[n]: {} for n in nodes}
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            out[mapping[u]][mapping[v]] = w
    return out


def markov_surrogate(items: np.ndarray, seed: int = 0, order: int = 2) -> np.ndarray:
    """Resample the stream from an order-2 Markov chain (keeps low-order marginals)."""
    rng = np.random.default_rng(seed)
    seq = [int(x) for x in items]
    T = len(seq)
    if T < 3:
        return np.array(seq, dtype=np.int64)
    order = min(order, 2)

    trans: dict[tuple[int, ...], dict[int, int]] = {}
    for t in range(order, T):
        ctx = tuple(seq[t - order:t])
        trans.setdefault(ctx, {})
        trans[ctx][seq[t]] = trans[ctx].get(seq[t], 0) + 1
    fallback: dict[int, int] = {}
    for x in seq:
        fallback[x] = fallback.get(x, 0) + 1

    def draw(counts: dict[int, int]) -> int:
        keys = list(counts)
        p = np.array([counts[k] for k in keys], dtype=float)
        p /= p.sum()
        return int(rng.choice(keys, p=p))

    out = seq[:order]
    for _ in range(order, T):
        ctx = tuple(out[-order:])
        if ctx in trans:
            out.append(draw(trans[ctx]))
        elif ctx[-1:] and (ctx[-1],) in trans:
            out.append(draw(trans[(ctx[-1],)]))
        else:
            out.append(draw(fallback))
    return np.array(out, dtype=np.int64)
