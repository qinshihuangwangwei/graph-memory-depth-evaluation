"""Information-matched baselines (manuscript Section 5.4)."""

from __future__ import annotations

import math

import numpy as np

from .mechanism import Graph


def _seen(items: np.ndarray, t: int) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for x in items[:t]:
        xi = int(x)
        if xi not in seen:
            seen.add(xi)
            out.append(xi)
    return out


def recency(items: np.ndarray, t: int, k: int) -> list[tuple[int, float]]:
    last: dict[int, int] = {}
    for i in range(t):
        last[int(items[i])] = i
    ordered = sorted(last.items(), key=lambda kv: -kv[1])[:k]
    return [(tok, 1.0 / (1 + i)) for i, (tok, _p) in enumerate(ordered)]


def frequency(items: np.ndarray, t: int, k: int) -> list[tuple[int, float]]:
    counts: dict[int, int] = {}
    for x in items[:t]:
        counts[int(x)] = counts.get(int(x), 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: -kv[1])[:k]
    return [(tok, float(c)) for tok, c in ordered]


def one_hop(graph: Graph, trace: dict[int, float], k: int) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for u, val in trace.items():
        for v, w in graph.adj.get(u, {}).items():
            if v in trace:
                continue
            scores[v] = scores.get(v, 0.0) + val * w
    return sorted(scores.items(), key=lambda kv: -kv[1])[:k]


def random_baseline(items: np.ndarray, t: int, k: int, rng: np.random.Generator
                    ) -> list[tuple[int, float]]:
    pool = _seen(items, t)
    if not pool:
        return []
    idx = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
    return [(pool[int(i)], 0.0) for i in idx]


def oracle(targets: list[int], k: int) -> list[tuple[int, float]]:
    return [(tok, 1.0) for tok in targets[:k]]


def bm25(items: np.ndarray, t: int, vocab: dict[int, str], k: int,
         k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
    """BM25 over surface strings, query = activity-trace tokens."""
    from .mechanism import activity_trace

    docs_tokens: dict[int, list[str]] = {}
    for tok in _seen(items, t):
        docs_tokens[tok] = vocab.get(tok, f"tok{tok}").split()
    if not docs_tokens:
        return []
    trace = activity_trace(items, t, h=20, beta=1.0)
    query: list[str] = []
    for tok in trace:
        query.extend(docs_tokens.get(tok, vocab.get(tok, f"tok{tok}").split()))

    N = len(docs_tokens)
    avgdl = sum(len(v) for v in docs_tokens.values()) / N
    df: dict[str, int] = {}
    for doc in docs_tokens.values():
        for w in set(doc):
            df[w] = df.get(w, 0) + 1
    scores: dict[int, float] = {}
    for tok, doc in docs_tokens.items():
        dl = len(doc)
        tf: dict[str, int] = {}
        for w in doc:
            tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for q in query:
            if q not in tf:
                continue
            idf = math.log(1 + (N - df.get(q, 0) + 0.5) / (df.get(q, 0) + 0.5))
            s += idf * (tf[q] * (k1 + 1)) / (tf[q] + k1 * (1 - b + b * dl / avgdl))
        if s > 0:
            scores[tok] = s
    return sorted(scores.items(), key=lambda kv: -kv[1])[:k]


def ppr(graph: Graph, trace: dict[int, float], k: int, alpha: float = 0.85
        ) -> list[tuple[int, float]]:
    """Personalized PageRank on the same co-occurrence graph."""
    import networkx as nx

    G = nx.Graph()
    for u, nbrs in graph.adj.items():
        for v, w in nbrs.items():
            if u < v:
                G.add_edge(u, v, weight=float(w))
    if G.number_of_nodes() == 0:
        return []
    personal = {n: 0.0 for n in G.nodes()}
    total = sum(trace.values()) or 1.0
    for tok, val in trace.items():
        if tok in personal:
            personal[tok] = val / total
    pr = nx.pagerank(G, alpha=alpha, personalization=personal,
                     weight="weight", max_iter=200, tol=1e-8)
    cands = [(n, s) for n, s in pr.items() if n not in trace]
    return sorted(cands, key=lambda kv: -kv[1])[:k]


def ppmi_svd(items: np.ndarray, t: int, window: int, trace: dict[int, float],
             k: int, dim: int = 50, gamma: float = 0.9) -> list[tuple[int, float]]:
    """PPMI + truncated SVD of the same co-occurrence matrix, cosine query."""
    from .mechanism import build_graph

    graph = build_graph(items[:t], window, gamma)
    nodes = graph.nodes
    if len(nodes) < 3:
        return []
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    # count matrix (symmetric co-occurrence counts, unweighted)
    C = np.zeros((n, n), dtype=float)
    for u, nbrs in graph.adj.items():
        for v, w in nbrs.items():
            C[idx[u], idx[v]] += w
    total = C.sum()
    if total <= 0:
        return []
    row = C.sum(axis=1, keepdims=True)
    col = C.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((C * total) / (row * col + 1e-12) + 1e-12)
    ppm = np.maximum(pmi, 0.0)

    # truncated SVD
    try:
        from scipy.sparse.linalg import svds
        U, S, Vt = svds(ppm, k=min(dim, n - 1))
        order = np.argsort(-S)
        U, S, Vt = U[:, order], S[order], Vt[order, :]
    except Exception:
        U, S, Vt = np.linalg.svd(ppm, full_matrices=False)
        U, S, Vt = U[:, :dim], S[:dim], Vt[:dim, :]
    emb = U * np.sqrt(S)
    q = np.zeros(emb.shape[1])
    wt = 0.0
    for tok, val in trace.items():
        if tok in idx:
            q += val * emb[idx[tok]]
            wt += val
    if wt > 0:
        q /= wt
    qn = np.linalg.norm(q)
    if qn == 0:
        return []
    sims = (emb @ q) / (np.linalg.norm(emb, axis=1) * qn + 1e-12)
    cands = [(nodes[i], float(sims[i])) for i in range(n) if nodes[i] not in trace]
    return sorted(cands, key=lambda kv: -kv[1])[:k]
