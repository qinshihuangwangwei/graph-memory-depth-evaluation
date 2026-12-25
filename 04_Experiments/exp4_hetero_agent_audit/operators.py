"""Graph diffusion, Query-Seeded PPR, RecvNorm-tau, Hybrid fusion, and
label-symmetric randomized tie-breaking operators for Experiment 4.

Semantic attribution notes (strictly enforced):
  - S1 (`Entity-Linked Dense-Soft Seed`) includes frontend all-MiniLM-L6-v2 entity-linking
    semantics and MUST NOT be attributed to pure graph structure alone.
  - S2 (`Lexical-Match Entity Baseline`) is a lexical-match baseline without dense
    embedding-based entity linking (NOT a "completely semantics-free baseline").
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from exp4_hetero_agent_audit.bipartite_graph import BipartiteMemoryGraph
from exp4_hetero_agent_audit.config import (
    DIFFUSION_L,
    DIFFUSION_LAMBDA,
    HYBRID_W_GRAPH,
    HYBRID_W_SEM,
    PPR_ALPHA,
    PPR_MAX_ITER,
    PPR_TOL,
    RECVNORM_TAU_MULT_PRIMARY,
    SEED_S1_K_LINK,
    SEED_S1_THETA_LINK,
    SEED_S3_K_UTT,
    SEED_S3_W_ENT,
    SEED_S3_W_UTT,
    TIE_TOL,
    ZSCORE_VAR_EPS,
)

# =============================================================================
# 1. Label-Symmetric Randomized Tie-Breaking (Tolerance 1e-12)
# =============================================================================


def rank_candidates_randomized(
    scores: np.ndarray,
    candidate_indices: np.ndarray,
    rng: np.random.Generator,
    *,
    tol: float = TIE_TOL,
) -> np.ndarray:
    """Rank candidate indices descending by score with label-symmetric randomized
    tie-breaking for any cluster of scores within tolerance `tol`.

    Guarantees that exact or near-exact ties (<= tol) have uniform permutation
    probability independent of node ID / label order.
    """
    cidx = np.asarray(candidate_indices, dtype=np.int64)
    if len(cidx) <= 1:
        return cidx.copy()

    vals = np.asarray(scores[cidx], dtype=np.float64)
    # Pre-shuffle before mergesort so initial tie ordering is already label-symmetric
    pre_perm = rng.permutation(len(cidx))
    cidx_shuf = cidx[pre_perm]
    vals_shuf = vals[pre_perm]

    order = np.argsort(-vals_shuf, kind="mergesort")
    cidx_sorted = cidx_shuf[order]
    vals_sorted = vals_shuf[order]

    out = cidx_sorted.copy()
    n = len(out)
    i = 0
    while i < n:
        j = i + 1
        head_val = vals_sorted[i]
        while j < n and abs(vals_sorted[j] - head_val) <= tol:
            j += 1
        if j - i > 1:
            perm = rng.permutation(j - i)
            out[i:j] = out[i:j][perm]
        i = j
    return out


def pairwise_win_symmetric(score_a: float, score_b: float, *, tol: float = TIE_TOL) -> float:
    """Exact expected win credit under label-symmetric randomized tie-breaking."""
    if score_a > score_b + tol:
        return 1.0
    if abs(score_a - score_b) <= tol:
        return 0.5
    return 0.0


# =============================================================================
# 2. Query Seed Distribution Construction (S1 Primary, S2 & S3 Ablations)
# =============================================================================


def build_seed_s1_dense_entity(
    graph: BipartiteMemoryGraph,
    query_mentions: list[str],
    query_text: str,
    emb_lookup: dict[str, np.ndarray],
    ent_emb_matrix: np.ndarray,
    *,
    k_link: int = SEED_S1_K_LINK,
    theta_link: float = SEED_S1_THETA_LINK,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """PRIMARY frozen seed strategy S1: Entity-Linked Dense-Soft Seed on V_ent.

    Contains frontend all-MiniLM-L6-v2 entity-linking semantics.
    """
    n_tot = graph.n_total
    n_utt = graph.n_utt
    n_ent = graph.n_ent
    o = np.zeros(n_tot, dtype=np.float64)

    if n_ent == 0:
        return o, {"strategy": "S1", "empty_graph": True, "used_fallback_query": True, "n_seed_nodes": 0}

    mentions = query_mentions if len(query_mentions) > 0 else [query_text]
    used_fallback_query = len(query_mentions) == 0
    n_argmax_fallbacks = 0

    raw_ent = np.zeros(n_ent, dtype=np.float64)
    for m in mentions:
        v_m = emb_lookup[m]
        sims = ent_emb_matrix @ v_m  # shape (n_ent,)
        above = np.flatnonzero(sims >= theta_link)
        if len(above) > 0:
            if len(above) > k_link:
                # Top-k with label-symmetric randomized tie-breaking
                if rng is None:
                    top_local = above[np.argsort(-sims[above])[:k_link]]
                else:
                    top_local = rank_candidates_randomized(sims, above, rng)[:k_link]
            else:
                top_local = above
            raw_ent[top_local] += np.maximum(sims[top_local], 1e-6)
        else:
            n_argmax_fallbacks += 1
            best_sim = float(np.max(sims))
            tied = np.flatnonzero(np.abs(sims - best_sim) <= TIE_TOL)
            if len(tied) > 1 and rng is not None:
                best_idx = int(tied[int(rng.integers(0, len(tied)))])
            else:
                best_idx = int(tied[0])
            raw_ent[best_idx] += max(best_sim, 1e-6)

    s_sum = float(raw_ent.sum())
    if s_sum > 0.0:
        o[n_utt:] = raw_ent / s_sum

    return o, {
        "strategy": "S1_Entity_Linked_Dense_Soft",
        "contains_frontend_minilm_semantics": True,
        "used_fallback_query": used_fallback_query,
        "n_mentions": len(mentions),
        "n_argmax_fallbacks": n_argmax_fallbacks,
        "n_seed_nodes": int(np.count_nonzero(o > 0.0)),
    }


def build_seed_s2_lexical_entity(
    graph: BipartiteMemoryGraph,
    query_mentions: list[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """ABLATION seed strategy S2: Lexical-match entity baseline (without dense
    embedding-based entity linking; NOT a 'completely semantics-free baseline')."""
    n_tot = graph.n_total
    n_utt = graph.n_utt
    o = np.zeros(n_tot, dtype=np.float64)

    matched = 0
    for m in query_mentions:
        local_idx = graph.entity_to_local_idx.get(m)
        if local_idx is not None:
            o[n_utt + local_idx] += 1.0
            matched += 1

    s_sum = float(o.sum())
    if s_sum > 0.0:
        o /= s_sum

    return o, {
        "strategy": "S2_Lexical_Match_Entity_Baseline",
        "uses_dense_entity_linking": False,
        "n_mentions": len(query_mentions),
        "n_exact_matches": matched,
        "is_empty_seed": bool(s_sum <= 0.0),
        "n_seed_nodes": int(np.count_nonzero(o > 0.0)),
    }


def build_seed_s3_dual_side(
    graph: BipartiteMemoryGraph,
    o_ent_s1: np.ndarray,
    s_sem_utt: np.ndarray,
    *,
    k_utt: int = SEED_S3_K_UTT,
    w_ent: float = SEED_S3_W_ENT,
    w_utt: float = SEED_S3_W_UTT,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """ABLATION seed strategy S3: Dual-Side Utterance + Entity Seed."""
    n_utt = graph.n_utt
    o_utt = np.zeros(graph.n_total, dtype=np.float64)
    if n_utt > 0:
        all_u = np.arange(n_utt, dtype=np.int64)
        if rng is None:
            top_u = all_u[np.argsort(-s_sem_utt)[: min(k_utt, n_utt)]]
        else:
            top_u = rank_candidates_randomized(s_sem_utt, all_u, rng)[: min(k_utt, n_utt)]
        wts = np.maximum(s_sem_utt[top_u], 1e-6)
        o_utt[top_u] = wts / float(wts.sum())

    if float(o_ent_s1.sum()) > 0.0 and float(o_utt.sum()) > 0.0:
        o = w_ent * o_ent_s1 + w_utt * o_utt
    elif float(o_utt.sum()) > 0.0:
        o = o_utt
    else:
        o = o_ent_s1.copy()

    s_sum = float(o.sum())
    if s_sum > 0.0:
        o /= s_sum

    return o, {
        "strategy": "S3_Dual_Side_Utterance_Entity_Seed",
        "n_seed_nodes": int(np.count_nonzero(o > 0.0)),
    }


# =============================================================================
# 3. Graph Diffusion, PPR, RecvNorm-P, RecvNorm-tau, and Hybrid Fusion
# =============================================================================


def score_graph_p(
    graph: BipartiteMemoryGraph,
    o: np.ndarray,
    *,
    L: int = DIFFUSION_L,
    lam: float = DIFFUSION_LAMBDA,
) -> np.ndarray:
    """Finite-depth row-normalized diffusion: a = sum_{l=1..L} lam^l (P^T)^l o."""
    a = np.zeros(graph.n_total, dtype=np.float64)
    if float(o.sum()) <= 0.0:
        return a
    v = np.asarray(o, dtype=np.float64).copy()
    for _ in range(L):
        v = lam * (graph.P_T @ v)
        a += v
    return a


def walk_profile(
    graph: BipartiteMemoryGraph,
    o: np.ndarray,
    *,
    L: int = DIFFUSION_L,
) -> np.ndarray:
    """Return matrix of shape (n_total, L) where column l-1 is (P^T)^l o."""
    prof = np.zeros((graph.n_total, L), dtype=np.float64)
    if float(o.sum()) <= 0.0:
        return prof
    v = np.asarray(o, dtype=np.float64).copy()
    for ell in range(L):
        v = graph.P_T @ v
        prof[:, ell] = v
    return prof


def score_ppr(
    graph: BipartiteMemoryGraph,
    o: np.ndarray,
    *,
    alpha: float = PPR_ALPHA,
    tol: float = PPR_TOL,
    max_iter: int = PPR_MAX_ITER,
) -> np.ndarray:
    """Exact Query-Seeded Personalized PageRank with dangling-node restart to o/||o||_1.

    Solves (I - alpha * P_bar^T) x = (1 - alpha) * o_tilde to l1 residual < tol.
    """
    n = graph.n_total
    s_o = float(np.sum(o))
    if n == 0 or s_o <= 0.0:
        return np.zeros(n, dtype=np.float64)
    ot = np.asarray(o, dtype=np.float64) / s_o
    dangling = (graph.deg_w <= 0.0)
    has_dangling = bool(np.any(dangling))

    x = ot.copy()
    P_T = graph.P_T
    one_minus_a = 1.0 - alpha

    for _ in range(max_iter):
        d_mass = float(x[dangling].sum()) if has_dangling else 0.0
        x_next = (one_minus_a + alpha * d_mass) * ot + alpha * (P_T @ x)
        if float(np.sum(np.abs(x_next - x))) < tol:
            x = x_next
            break
        x = x_next
    return np.maximum(x, 0.0)


def compute_tau_value(
    graph: BipartiteMemoryGraph,
    *,
    tau_mult: float = RECVNORM_TAU_MULT_PRIMARY,
    tau_scope: str = "utt",
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute per-node semi-saturation constant vector tau(v) cleanly.

    Scopes:
      - 'utt':    tau = tau_mult * median{d_u : u in V_utt, d_u > 0} (shared scalar)
      - 'global': tau = tau_mult * median{d_v : v in V_utt U V_ent, d_v > 0} (shared scalar)
      - 'type_stratified': tau_utt on V_utt, tau_ent on V_ent (diagnostic only)
    """
    if tau_mult < 0.0:
        raise ValueError(f"tau_mult must be >= 0, got {tau_mult}")
    n_tot = graph.n_total
    d_all = graph.deg_w
    d_utt = d_all[: graph.n_utt]
    d_ent = d_all[graph.n_utt :]

    pos_all = d_all[d_all > 0.0]
    pos_utt = d_utt[d_utt > 0.0]
    pos_ent = d_ent[d_ent > 0.0]

    med_all = float(np.median(pos_all)) if len(pos_all) > 0 else 1.0
    med_utt = float(np.median(pos_utt)) if len(pos_utt) > 0 else 1.0
    med_ent = float(np.median(pos_ent)) if len(pos_ent) > 0 else 1.0

    info = {
        "med_global": med_all,
        "med_utt": med_utt,
        "med_ent": med_ent,
        "tau_mult": float(tau_mult),
    }

    if math.isinf(tau_mult):
        return np.full(n_tot, math.inf, dtype=np.float64), info
    if tau_mult == 0.0:
        return np.zeros(n_tot, dtype=np.float64), info

    if tau_scope == "global":
        t_val = tau_mult * med_all
        info["tau_used"] = t_val
        return np.full(n_tot, t_val, dtype=np.float64), info
    if tau_scope == "utt":
        t_val = tau_mult * med_utt
        info["tau_used"] = t_val
        return np.full(n_tot, t_val, dtype=np.float64), info
    if tau_scope == "type_stratified":
        tau_vec = np.empty(n_tot, dtype=np.float64)
        tau_vec[: graph.n_utt] = tau_mult * med_utt
        tau_vec[graph.n_utt :] = tau_mult * med_ent
        info["tau_used_utt"] = tau_mult * med_utt
        info["tau_used_ent"] = tau_mult * med_ent
        return tau_vec, info
    raise ValueError(f"Unknown tau_scope: {tau_scope}")


def score_recv_norm_p(
    graph: BipartiteMemoryGraph,
    o: np.ndarray,
    *,
    L: int = DIFFUSION_L,
    lam: float = DIFFUSION_LAMBDA,
    a_precomputed: np.ndarray | None = None,
) -> np.ndarray:
    """Unsmoothed receiver-degree-corrected diffusion: D^+ a_q (0 where d_v == 0)."""
    a = score_graph_p(graph, o, L=L, lam=lam) if a_precomputed is None else a_precomputed
    d = graph.deg_w
    return np.divide(a, d, out=np.zeros_like(a), where=d > 0.0)


def score_recv_norm_tau(
    graph: BipartiteMemoryGraph,
    o: np.ndarray,
    *,
    L: int = DIFFUSION_L,
    lam: float = DIFFUSION_LAMBDA,
    tau_mult: float = RECVNORM_TAU_MULT_PRIMARY,
    tau_scope: str = "utt",
    a_precomputed: np.ndarray | None = None,
) -> np.ndarray:
    """Divisive-normalization receiver diffusion: (D + diag(tau))^+ a_q.

    Exact mathematical boundaries:
      - tau_mult == 0.0 : identical to RecvNorm-P (with 0/0 -> 0.0 for isolated nodes)
      - tau_mult == inf : identical to Graph-P (ranking limit as tau -> +inf)
      - d_v == 0        : a_q(v) == 0 -> output 0.0 cleanly (never NaN/Inf)
    """
    a = score_graph_p(graph, o, L=L, lam=lam) if a_precomputed is None else a_precomputed
    if math.isinf(tau_mult):
        return a.copy()
    if tau_mult == 0.0:
        return score_recv_norm_p(graph, o, L=L, lam=lam, a_precomputed=a)

    tau_vec, _ = compute_tau_value(graph, tau_mult=tau_mult, tau_scope=tau_scope)
    denom = graph.deg_w + tau_vec
    return np.divide(a, denom, out=np.zeros_like(a), where=denom > 0.0)


def zscore_on_pool(
    scores: np.ndarray,
    pool_indices: np.ndarray,
    *,
    var_eps: float = ZSCORE_VAR_EPS,
) -> tuple[np.ndarray, bool]:
    """Standardize `scores` over candidate pool `pool_indices` (ddof=0) with variance floor.

    Returns (z_full_array, is_degenerate). If SD <= var_eps, returns zeros on pool
    and flags `is_degenerate=True` to prevent NaN/Inf explosions.
    """
    z = np.zeros_like(scores, dtype=np.float64)
    vals = np.asarray(scores[pool_indices], dtype=np.float64)
    if len(vals) == 0:
        return z, True
    sd = float(np.std(vals, ddof=0))
    if sd <= var_eps:
        return z, True
    mu = float(np.mean(vals))
    z[pool_indices] = (vals - mu) / sd
    return z, False


def score_hybrid_pool(
    s_sem: np.ndarray,
    s_graph: np.ndarray,
    pool_indices: np.ndarray,
    *,
    w_sem: float = HYBRID_W_SEM,
    w_graph: float = HYBRID_W_GRAPH,
    var_eps: float = ZSCORE_VAR_EPS,
) -> tuple[np.ndarray, dict[str, bool]]:
    """Compute equal-weight pool-standardized hybrid: w_sem * z_sem + w_graph * z_graph."""
    z_sem, deg_sem = zscore_on_pool(s_sem, pool_indices, var_eps=var_eps)
    z_g, deg_g = zscore_on_pool(s_graph, pool_indices, var_eps=var_eps)
    return w_sem * z_sem + w_graph * z_g, {"sem_degenerate": deg_sem, "graph_degenerate": deg_g}


def bfs_distances_from_seed(graph: BipartiteMemoryGraph, o: np.ndarray) -> np.ndarray:
    """Unweighted BFS shortest-path distances from seed support S(o) in sparse W > 0."""
    n = graph.n_total
    dist = np.full(n, -1, dtype=np.int64)
    q: deque[int] = deque()
    seed_nodes = np.flatnonzero(o > 0.0)
    for idx in seed_nodes:
        i = int(idx)
        dist[i] = 0
        q.append(i)

    indptr = graph.W.indptr
    indices = graph.W.indices
    while q:
        u = q.popleft()
        d_next = dist[u] + 1
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if dist[v] == -1:
                dist[v] = d_next
                q.append(v)
    return dist
