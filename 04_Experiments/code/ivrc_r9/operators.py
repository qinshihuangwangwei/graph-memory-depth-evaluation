"""Unified deterministic graph memory operators and structural audit utilities."""
from __future__ import annotations

from collections import deque
import math
import numpy as np


def build_cooccurrence_matrix(items: np.ndarray, t: int, window: int = 10,
                              gamma: float = 0.9) -> tuple[list[int], dict[int, int], np.ndarray]:
    """Build symmetric weighted co-occurrence matrix W on prefix items[:t] (vectorized)."""
    arr = np.asarray(items[:t], dtype=np.int64)
    uniq, inv = np.unique(arr, return_inverse=True)
    nodes = [int(x) for x in uniq]
    idx = {tok: i for i, tok in enumerate(nodes)}
    n = len(nodes)
    W = np.zeros((n, n), dtype=np.float64)
    T_pref = len(inv)
    for lag in range(1, min(window + 1, T_pref)):
        u = inv[:-lag]
        v = inv[lag:]
        mask = u != v
        if not np.any(mask):
            continue
        wt = gamma ** (lag - 1)
        um = u[mask]
        vm = v[mask]
        np.add.at(W, (um, vm), wt)
        np.add.at(W, (vm, um), wt)
    return nodes, idx, W


def build_trace_vector(items: np.ndarray, t: int, nodes: list[int],
                       idx: dict[int, int], h: int = 50,
                       beta: float = 0.8) -> tuple[np.ndarray, dict[int, int]]:
    """Causal recency trace o_t over last h items before probe t, plus last_occ map."""
    seq = [int(x) for x in items[:t]]
    last: dict[int, int] = {}
    for pos, tok in enumerate(seq):
        last[tok] = pos
    o = np.zeros(len(nodes), dtype=np.float64)
    for tok, pos in last.items():
        gap = len(seq) - 1 - pos
        if gap < h:
            o[idx[tok]] = beta ** gap
    return o, last


def eligible_mask(nodes: list[int], last: dict[int, int], t: int,
                  h: int = 50, h_ref: int = 20) -> np.ndarray:
    """Common eligible pool: seen before t, outside trace (gap >= h), and gap >= h_ref."""
    min_gap = max(h, h_ref)
    return np.array([(t - 1 - last[tok]) >= min_gap for tok in nodes], dtype=bool)


def row_stochastic(W: np.ndarray) -> np.ndarray:
    d = W.sum(axis=1, keepdims=True)
    return np.divide(W, d, out=np.zeros_like(W), where=d > 0)


def sym_normalized(W: np.ndarray) -> np.ndarray:
    d = W.sum(axis=1)
    inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-30)), 0.0)
    return (W * inv_sqrt[:, None]) * inv_sqrt[None, :]


def score_mechanism_p(W: np.ndarray, o: np.ndarray, L: int = 3,
                      lam: float = 0.85) -> np.ndarray:
    """Finite-depth row-normalized spreading activation: sum_{l=1..L} lam^l (P^l)^T o."""
    P = row_stochastic(W)
    a = np.zeros_like(o, dtype=np.float64)
    v = o.astype(np.float64).copy()
    for _ in range(L):
        v = lam * (P.T @ v)
        a += v
    return a


def score_sym_diff(W: np.ndarray, o: np.ndarray, L: int = 3,
                   lam: float = 0.85) -> np.ndarray:
    """Symmetrically normalized diffusion: sum_{l=1..L} lam^l S^l o, S=D^{-1/2}WD^{-1/2}."""
    S = sym_normalized(W)
    a = np.zeros_like(o, dtype=np.float64)
    v = o.astype(np.float64).copy()
    for _ in range(L):
        v = lam * (S @ v)
        a += v
    return a


def score_recv_norm_p(W: np.ndarray, o: np.ndarray, L: int = 3,
                      lam: float = 0.85) -> np.ndarray:
    """Receiver-degree-corrected diffusion: D^{-1} a_t (eliminates stationary pi_v ~ d_v hub bias)."""
    a = score_mechanism_p(W, o, L=L, lam=lam)
    d = W.sum(axis=1)
    return np.divide(a, d, out=np.zeros_like(a), where=d > 0)


def score_recv_norm_tau(W: np.ndarray, o: np.ndarray, L: int = 3,
                        lam: float = 0.85, tau_mult: float = 1.0) -> np.ndarray:
    """Divisive-normalization receiver diffusion: (D_t + tau*I)^{-1} a_t,
    with tau = tau_mult * median(d_v > 0).
    Interpolates smoothly from RecvNorm-P (tau_mult=0) to Mechanism-P (tau_mult=inf)."""
    if tau_mult < 0.0:
        raise ValueError(f"tau_mult must be >= 0, got {tau_mult}")
    a = score_mechanism_p(W, o, L=L, lam=lam)
    if math.isinf(tau_mult):
        return a
    d = W.sum(axis=1)
    if tau_mult == 0.0:
        return np.divide(a, d, out=np.zeros_like(a), where=d > 0)
    pos = d[d > 0]
    med = float(np.median(pos)) if len(pos) > 0 else 1.0
    tau = tau_mult * med
    denom = d + tau
    return np.divide(a, denom, out=np.zeros_like(a), where=denom > 0)


def score_ppr(W: np.ndarray, o: np.ndarray, alpha: float = 0.85) -> np.ndarray:
    """Exact linear-system Personalized PageRank on weighted graph W with restart o/||o||_1."""
    n = len(o)
    s_o = float(o.sum())
    if n == 0 or s_o <= 0:
        return np.zeros(n, dtype=np.float64)
    ot = o / s_o
    P = row_stochastic(W)
    zero_rows = P.sum(axis=1) == 0
    if np.any(zero_rows):
        P[zero_rows] = ot
    A = np.eye(n) - alpha * P.T
    x = np.linalg.solve(A, (1.0 - alpha) * ot)
    return np.maximum(x, 0.0)


def score_one_step_p(W: np.ndarray, o: np.ndarray, lam: float = 0.85) -> np.ndarray:
    """Exact depth-1 row-normalized ablation: lam * P^T o."""
    P = row_stochastic(W)
    return lam * (P.T @ o)


def score_one_hop_raw(W: np.ndarray, o: np.ndarray) -> np.ndarray:
    """Unnormalized one-hop co-occurrence: W^T o."""
    return W.T @ o


def score_ppmi_svd_det(W: np.ndarray, o: np.ndarray, dim: int = 30) -> np.ndarray:
    """Deterministic full-SVD PPMI cosine similarity (fixes unseeded svds bug)."""
    n = len(o)
    total = float(W.sum())
    if n < 3 or total <= 0 or float(o.sum()) <= 0:
        return np.zeros(n, dtype=np.float64)
    row = W.sum(axis=1, keepdims=True)
    col = W.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((W * total) / (row @ col + 1e-12) + 1e-12)
    ppm = np.maximum(pmi, 0.0)
    U, S, _ = np.linalg.svd(ppm, full_matrices=False)
    k_dim = min(dim, len(S))
    emb = U[:, :k_dim] * np.sqrt(np.maximum(S[:k_dim], 0.0))
    q = (o @ emb) / float(o.sum())
    qn = float(np.linalg.norm(q))
    if qn <= 1e-15:
        return np.zeros(n, dtype=np.float64)
    norms = np.linalg.norm(emb, axis=1)
    return (emb @ q) / (norms * qn + 1e-12)


ALL_GRAPH_OPERATORS = (
    "mechanism_p",
    "sym_diff",
    "recv_norm_p",
    "ppr",
    "one_step_p",
    "one_hop_raw",
)


def compute_operator(name: str, W: np.ndarray, o: np.ndarray, *,
                     L: int = 3, lam: float = 0.85, alpha: float = 0.85,
                     svd_dim: int = 30, tau_mult: float = 1.0) -> np.ndarray:
    if name == "mechanism_p":
        return score_mechanism_p(W, o, L=L, lam=lam)
    if name == "sym_diff":
        return score_sym_diff(W, o, L=L, lam=lam)
    if name == "recv_norm_p":
        return score_recv_norm_p(W, o, L=L, lam=lam)
    if name == "recv_norm_tau":
        return score_recv_norm_tau(W, o, L=L, lam=lam, tau_mult=tau_mult)
    if name == "ppr":
        return score_ppr(W, o, alpha=alpha)
    if name == "one_step_p":
        return score_one_step_p(W, o, lam=lam)
    if name == "one_hop_raw":
        return score_one_hop_raw(W, o)
    if name == "ppmi_svd":
        return score_ppmi_svd_det(W, o, dim=svd_dim)
    raise KeyError(f"Unknown operator: {name}")


def select_topk(scores: np.ndarray, nodes: list[int], elig: np.ndarray, k: int,
                *, tie_mode: str = "deterministic_id",
                rng: np.random.Generator | None = None,
                tol: float = 1e-12) -> list[int]:
    """Select top-k eligible positive-score nodes with explicit tie-breaking."""
    cands = [(nodes[i], float(scores[i])) for i in range(len(nodes))
             if elig[i] and scores[i] > 0.0]
    if not cands:
        return []
    if tie_mode == "deterministic_id":
        cands.sort(key=lambda r: (-r[1], r[0]))
        return [tok for tok, _ in cands[:k]]
    if tie_mode == "randomized":
        if rng is None:
            rng = np.random.default_rng(0)
        # Quantize near-equal ties within tol so floating noise doesn't break exact ties
        cands.sort(key=lambda r: -r[1])
        out: list[int] = []
        i = 0
        while i < len(cands) and len(out) < k:
            j = i + 1
            while j < len(cands) and abs(cands[j][1] - cands[i][1]) <= tol:
                j += 1
            group = [tok for tok, _ in cands[i:j]]
            if len(group) > 1:
                perm = rng.permutation(len(group))
                group = [group[p] for p in perm]
            need = k - len(out)
            out.extend(group[:need])
            i = j
        return out
    raise ValueError(f"Unknown tie_mode: {tie_mode}")


def bfs_distances_from_trace(W: np.ndarray, o: np.ndarray) -> np.ndarray:
    """Unweighted shortest-path distances from trace support S(o) in W > 0."""
    n = len(o)
    dist = np.full(n, -1, dtype=int)
    q: deque[int] = deque()
    for i in range(n):
        if o[i] > 0:
            dist[i] = 0
            q.append(i)
    while q:
        u = q.popleft()
        nbrs = np.flatnonzero(W[u] > 0)
        for v in nbrs:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(int(v))
    return dist


def local_observables(items: np.ndarray, t: int, nodes: list[int],
                      idx: dict[int, int], W: np.ndarray, o: np.ndarray,
                      last: dict[int, int], tok: int) -> dict:
    i = idx[tok]
    bfs = bfs_distances_from_trace(W, o)
    return {
        "frequency": int(np.sum(items[:t] == tok)),
        "distance": int(t - last[tok]),
        "degree": int(np.count_nonzero(W[i] > 0)),
        "weight": float(W[i].sum()),
        "bfs": int(bfs[i]),
    }


def theorem3_bounds(W: np.ndarray, o: np.ndarray, idx_a: int, idx_b: int,
                    *, L: int = 3, lam: float = 0.85, alpha: float = 0.85,
                    extra_swaps: list[tuple[int, int]] | None = None) -> dict:
    """Compute exact Theorem 3 involution perturbation bounds (bi-localized adjoint,
    visit-weighted local l1, and global l1) for finite-depth diffusion and PPR."""
    n = len(o)
    P = row_stochastic(W)
    Pi = np.eye(n)
    swaps = [(idx_a, idx_b)] + list(extra_swaps or [])
    for u, v in swaps:
        Pi[u, u] = Pi[v, v] = 0.0
        Pi[u, v] = Pi[v, u] = 1.0
    # Verify Pi fixes o
    trace_defect = float(np.sum(np.abs(Pi @ o - o)))
    P_tilde = Pi.T @ P @ Pi
    E = P_tilde - P
    E_inf = float(np.max(np.sum(np.abs(E), axis=1)))

    c_L = sum(ell * (lam ** ell) for ell in range(1, L + 1))
    o_l1 = float(np.sum(np.abs(o)))
    diff_global = 0.5 * o_l1 * E_inf * c_L
    ppr_global = 0.5 * (alpha / (1.0 - alpha)) * E_inf

    Q = P.T
    Qm_o = [o.copy()]
    for _ in range(L - 1):
        Qm_o.append(Q @ Qm_o[-1])

    # Backward antisymmetric dipole sensitivity: P_tilde^j (e_a - e_b),
    # guaranteeing ||0.5 * P_tilde^j (e_a - e_b)||_inf <= 0.5 on every graph!
    d_ab = np.zeros(n, dtype=np.float64)
    d_ab[idx_a] = 1.0
    d_ab[idx_b] = -1.0
    Pt_d = [d_ab.copy()]
    for _ in range(L - 1):
        Pt_d.append(P_tilde @ Pt_d[-1])

    loc_sum = 0.0
    adj_sum = 0.0
    for ell in range(1, L + 1):
        w_ell = lam ** ell
        for m in range(ell):
            et_q = E.T @ Qm_o[m]
            loc_sum += w_ell * float(np.sum(np.abs(et_q)))
            adj_sum += w_ell * float(np.abs(Pt_d[ell - 1 - m]) @ np.abs(et_q))
    diff_local = 0.5 * loc_sum
    diff_adjoint = 0.5 * adj_sum

    # PPR (matching score_ppr dangling-node handling)
    s_o = float(o.sum())
    ot = o / s_o if s_o > 0 else np.zeros(n, dtype=np.float64)
    P_fix = P.copy()
    zr = P_fix.sum(axis=1) == 0
    if np.any(zr):
        P_fix[zr] = ot
    Pt_fix = Pi.T @ P_fix @ Pi
    E_fix = Pt_fix - P_fix
    x = score_ppr(W, o, alpha=alpha)
    et_x = E_fix.T @ x
    ppr_local = 0.5 * (alpha / (1.0 - alpha)) * float(np.sum(np.abs(et_x)))
    r_ppr = np.linalg.solve(np.eye(n) - alpha * Pt_fix, d_ab)
    ppr_adjoint = 0.5 * alpha * float(np.abs(r_ppr) @ np.abs(et_x))

    return {
        "trace_defect": trace_defect,
        "E_inf": E_inf,
        "diff_adjoint": diff_adjoint,
        "diff_global": diff_global,
        "diff_local": diff_local,
        "ppr_adjoint": ppr_adjoint,
        "ppr_global": ppr_global,
        "ppr_local": ppr_local,
    }


def walk_profile(W: np.ndarray, o: np.ndarray, L: int = 3) -> np.ndarray:
    """Return matrix of shape (n, L) with column l-1 equal to (P^l)^T o."""
    P = row_stochastic(W)
    n = len(o)
    prof = np.zeros((n, L), dtype=np.float64)
    v = o.astype(np.float64).copy()
    for ell in range(L):
        v = P.T @ v
        prof[:, ell] = v
    return prof
