"""Two strictly independent bipartite Graph-Rewired null models with full
degree-conservation assertions, chain mixing diagnostics, and MC SE gating.

Null Model 1: `bipartite_unweighted`
  - Simple bipartite double-edge-swap MCMC (edge-slot endpoint swap on `e_arr`).
  - Exact invariants: strict bipartiteness, simple-graph constraint (no multi-edges),
    exact node unweighted degrees (max |deg_rew - deg| == 0), AND exact per-utterance
    incident edge-weight multiset (hence utterance weighted degree d_u is strictly
    conserved, max |d_u_rew - d_u| == 0, while entity weighted degrees d_e drift).
  - Mixing diagnostics (multi-chain overdispersed split-Rhat, Geyer IPS ESS,
    between-chain mean differences, multi-lag autocorrelations) evaluate convergence
    within this exact reachable subspace.

Null Model 2: `bipartite_weighted`
  - Bipartite stub-configuration null on integer contingency table B_{ue} = tf(u, e).
  - Exact target distribution (Fisher-Yates / multivariate hypergeometric stub-matching
    distribution): P(B') = [prod_u r_u! prod_e c_e!] / [M! prod_{u,e} B'_{ue}!].
  - Preserves: strict bipartiteness, non-negative integrality, and EXACT node
    weighted degrees (strengths) on BOTH partitions (max |d_rew - d| == 0);
    unweighted degrees drift as parallel stubs coalesce via sum_duplicates().
  - Admits exact zero-burn-in i.i.d. draws (`sample_bipartite_weighted_iid_config`),
    proven mathematically equivalent to the stationary distribution of the unit-stub
    swap MCMC (`rewire_bipartite_weighted_mcmc`).

NEVER merges the two null models.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from exp4_hetero_agent_audit.bipartite_graph import (
    BipartiteMemoryGraph,
    assert_strict_bipartite_invariants,
    build_bipartite_graph_from_matrix,
)
from exp4_hetero_agent_audit.config import (
    NULL_CHECKPOINTS,
    NULL_RHAT_MAX,
    NULL_SWAPS_FACTOR,
)


@dataclass
class RewireDrawDiagnostics:
    null_type: str
    acceptance_rate: float
    n_attempts: int
    n_accepted: int
    max_unw_deg_dev: int
    mean_unw_deg_dev: float
    max_wgt_deg_dev: float
    mean_wgt_deg_dev: float
    retention_curve: dict[str, float]
    final_edge_retention: float
    trace_proj_stat: float  # Structural mixing scalar (mean 2-hop utterance projection weight)
    max_utt_wgt_deg_dev: float = 0.0
    max_ent_wgt_deg_dev: float = 0.0


def _edge_retention_unweighted(orig_edges: set[tuple[int, int]], cur_edges: set[tuple[int, int]]) -> float:
    return float(len(orig_edges & cur_edges) / max(1, len(orig_edges)))


def _bipartite_proj_mixing_stat(B_csr: sparse.csr_matrix) -> float:
    """Fast structural graph scalar for split-Rhat / autocorrelation chain mixing:
    normalized Frobenius energy ||B B^T||_F^2 / (sum(B)^2) capturing 2-hop
    utterance co-entity clustering structure (strictly label-free)."""
    tot = float(B_csr.sum())
    if tot <= 0.0:
        return 0.0
    proj = B_csr @ B_csr.T
    # Exclude diagonal (self-loops = sum_e B_{ue}^2) to measure cross-utterance clustering
    proj.setdiag(0.0)
    proj.eliminate_zeros()
    return float(np.sum(proj.data ** 2) / (tot ** 2))


def rewire_bipartite_unweighted_mcmc(
    graph: BipartiteMemoryGraph,
    rng: np.random.Generator,
    *,
    swaps_factor: int = NULL_SWAPS_FACTOR,
    checkpoints: tuple[int, ...] = NULL_CHECKPOINTS,
    orig_edges_ref: set[tuple[int, int]] | None = None,
) -> tuple[BipartiteMemoryGraph, RewireDrawDiagnostics]:
    """Null Model 1: Simple bipartite unweighted-degree-preserving double-edge swap.

    Exact kernel invariant (preserved verbatim): swaps only `e_arr` endpoints while
    keeping `(u_arr, w_arr)` paired, so unweighted degrees `deg(v)` AND each utterance's
    incident weight multiset (hence utterance weighted degree `d_u`) are strictly
    conserved, while entity weighted degrees `d_e` drift when edge weights vary.
    """
    B_coo = graph.B.tocoo()
    m = int(B_coo.nnz)
    if m < 4:
        diag = RewireDrawDiagnostics(
            null_type="bipartite_unweighted",
            acceptance_rate=0.0,
            n_attempts=0,
            n_accepted=0,
            max_unw_deg_dev=0,
            mean_unw_deg_dev=0.0,
            max_wgt_deg_dev=0.0,
            mean_wgt_deg_dev=0.0,
            retention_curve={str(c): 1.0 for c in checkpoints},
            final_edge_retention=1.0,
            trace_proj_stat=_bipartite_proj_mixing_stat(graph.B),
            max_utt_wgt_deg_dev=0.0,
            max_ent_wgt_deg_dev=0.0,
        )
        return graph, diag

    u_arr = B_coo.row.astype(np.int64).copy()
    e_arr = B_coo.col.astype(np.int64).copy()
    w_arr = B_coo.data.astype(np.float64).copy()

    start_edges = {(int(u_arr[k]), int(e_arr[k])) for k in range(m)}
    ref_edges = start_edges if orig_edges_ref is None else orig_edges_ref
    edge_set = set(start_edges)

    attempts = int(swaps_factor * m)
    cp_steps = {int(c * m): str(c) for c in checkpoints if c <= swaps_factor}
    retention_curve: dict[str, float] = {}

    i1_arr = rng.integers(0, m, size=attempts)
    i2_arr = rng.integers(0, m, size=attempts)
    accepted = 0

    for step in range(attempts):
        i1 = int(i1_arr[step])
        i2 = int(i2_arr[step])
        if i1 != i2:
            u1 = int(u_arr[i1])
            e1 = int(e_arr[i1])
            u2 = int(u_arr[i2])
            e2 = int(e_arr[i2])
            if u1 != u2 and e1 != e2:
                if (u1, e2) not in edge_set and (u2, e1) not in edge_set:
                    edge_set.remove((u1, e1))
                    edge_set.remove((u2, e2))
                    edge_set.add((u1, e2))
                    edge_set.add((u2, e1))
                    e_arr[i1] = e2
                    e_arr[i2] = e1
                    accepted += 1
        step1 = step + 1
        if step1 in cp_steps:
            retention_curve[cp_steps[step1]] = _edge_retention_unweighted(ref_edges, edge_set)

    B_rew = sparse.csr_matrix(
        (w_arr, (u_arr, e_arr)),
        shape=(graph.n_utt, graph.n_ent),
        dtype=np.float64,
    )
    g_rew = build_bipartite_graph_from_matrix(
        sample_id=graph.sample_id,
        entities=graph.entities,
        B=B_rew,
        weight_mode=graph.weight_mode,
    )
    assert_strict_bipartite_invariants(g_rew)

    unw_dev = np.abs(g_rew.deg_unw - graph.deg_unw)
    wgt_dev = np.abs(g_rew.deg_w - graph.deg_w)
    utt_wgt_dev = float(np.max(wgt_dev[: graph.n_utt])) if graph.n_utt > 0 else 0.0
    ent_wgt_dev = float(np.max(wgt_dev[graph.n_utt :])) if graph.n_ent > 0 else 0.0
    max_unw = int(np.max(unw_dev))
    if max_unw != 0:
        raise AssertionError(f"Unweighted null violated unweighted degree conservation: max_dev={max_unw}")
    if utt_wgt_dev > 1e-9:
        raise AssertionError(
            f"Unweighted null violated utterance weighted-degree invariant: max_utt_dev={utt_wgt_dev}"
        )

    final_ret = _edge_retention_unweighted(ref_edges, edge_set)
    diag = RewireDrawDiagnostics(
        null_type="bipartite_unweighted",
        acceptance_rate=float(accepted / max(1, attempts)),
        n_attempts=attempts,
        n_accepted=accepted,
        max_unw_deg_dev=max_unw,
        mean_unw_deg_dev=float(np.mean(unw_dev)),
        max_wgt_deg_dev=float(np.max(wgt_dev)),
        mean_wgt_deg_dev=float(np.mean(wgt_dev)),
        retention_curve=retention_curve,
        final_edge_retention=final_ret,
        trace_proj_stat=_bipartite_proj_mixing_stat(g_rew.B),
        max_utt_wgt_deg_dev=utt_wgt_dev,
        max_ent_wgt_deg_dev=ent_wgt_dev,
    )
    return g_rew, diag


def _init_repulsed_unweighted_graph(
    graph: BipartiteMemoryGraph,
    rng: np.random.Generator,
    *,
    swaps_factor: int = 20,
) -> BipartiteMemoryGraph:
    """Overdispersed pre-burn-in starting state inside the exact Rew-Unw reachable subspace.

    Applies valid Rew-Unw simple-bipartite swaps that strictly avoid re-creating original
    edges, pushing initial edge retention well below equilibrium while preserving exact
    unweighted degrees and per-utterance incident weight multisets. Used STRICTLY as a
    pre-burn-in starting point; all subsequent burn-in and sampling use the unmodified
    symmetric Rew-Unw kernel.
    """
    B_coo = graph.B.tocoo()
    m = int(B_coo.nnz)
    if m < 4:
        return graph

    u_arr = B_coo.row.astype(np.int64).copy()
    e_arr = B_coo.col.astype(np.int64).copy()
    w_arr = B_coo.data.astype(np.float64).copy()
    orig_edges = {(int(u_arr[k]), int(e_arr[k])) for k in range(m)}
    edge_set = set(orig_edges)

    attempts = int(swaps_factor * m)
    i1_arr = rng.integers(0, m, size=attempts)
    i2_arr = rng.integers(0, m, size=attempts)

    for step in range(attempts):
        i1 = int(i1_arr[step])
        i2 = int(i2_arr[step])
        if i1 != i2:
            u1 = int(u_arr[i1])
            e1 = int(e_arr[i1])
            u2 = int(u_arr[i2])
            e2 = int(e_arr[i2])
            if u1 != u2 and e1 != e2:
                if (u1, e2) not in edge_set and (u2, e1) not in edge_set:
                    # Strictly avoid re-introducing original edges (pushes retention toward 0)
                    if (u1, e2) not in orig_edges and (u2, e1) not in orig_edges:
                        edge_set.remove((u1, e1))
                        edge_set.remove((u2, e2))
                        edge_set.add((u1, e2))
                        edge_set.add((u2, e1))
                        e_arr[i1] = e2
                        e_arr[i2] = e1

    B_init = sparse.csr_matrix(
        (w_arr, (u_arr, e_arr)),
        shape=(graph.n_utt, graph.n_ent),
        dtype=np.float64,
    )
    g_init = build_bipartite_graph_from_matrix(
        sample_id=graph.sample_id,
        entities=graph.entities,
        B=B_init,
        weight_mode=graph.weight_mode,
    )
    assert_strict_bipartite_invariants(g_init)
    if not np.array_equal(g_init.deg_unw, graph.deg_unw):
        raise AssertionError("Overdispersed init violated unweighted degree conservation.")
    if float(np.max(np.abs(g_init.deg_w[: graph.n_utt] - graph.deg_w[: graph.n_utt]))) > 1e-9:
        raise AssertionError("Overdispersed init violated utterance weighted-degree invariant.")
    return g_init


def init_overdispersed_unweighted_chains(
    graph: BipartiteMemoryGraph,
    rng: np.random.Generator,
    *,
    n_chains: int = 4,
) -> tuple[list[BipartiteMemoryGraph], list[dict[str, Any]]]:
    """Create overdispersed starting states for multi-chain Rew-Unw MCMC.

    Every starting state lies in the exact reachable subspace of `rewire_bipartite_unweighted_mcmc`:
      - Chain 0 (`orig_anchored`): original graph (retention = 1.0, high 2-hop energy)
      - Chain 1 (`low_overlap_repulsed`): edge-repulsed start (retention pushed below equilibrium)
      - Chain 2 (`medium_random_walk`): 15*|E| independent random swaps from graph
      - Chain 3 (`far_random_from_repulsed`): 30*|E| random swaps from an independent repulsed start
    """
    B_coo = graph.B.tocoo()
    orig_edges = {(int(B_coo.row[k]), int(B_coo.col[k])) for k in range(B_coo.nnz)}
    starts: list[BipartiteMemoryGraph] = []
    meta: list[dict[str, Any]] = []

    for c in range(n_chains):
        if c == 0:
            g0 = graph
            label = "orig_anchored"
        elif c == 1:
            g0 = _init_repulsed_unweighted_graph(graph, rng, swaps_factor=20)
            label = "low_overlap_repulsed"
        elif c == 2:
            g0, _ = rewire_bipartite_unweighted_mcmc(
                graph, rng, swaps_factor=15, checkpoints=(15,), orig_edges_ref=orig_edges
            )
            label = "medium_random_walk_15E"
        else:
            g_rep = _init_repulsed_unweighted_graph(graph, rng, swaps_factor=15)
            g0, _ = rewire_bipartite_unweighted_mcmc(
                g_rep, rng, swaps_factor=30, checkpoints=(30,), orig_edges_ref=orig_edges
            )
            label = f"far_random_from_repulsed_30E_c{c}"

        b0 = g0.B.tocoo()
        cur_edges = {(int(b0.row[k]), int(b0.col[k])) for k in range(b0.nnz)}
        starts.append(g0)
        meta.append({
            "chain_idx": c,
            "init_strategy": label,
            "init_edge_retention": _edge_retention_unweighted(orig_edges, cur_edges),
            "init_proj_stat": _bipartite_proj_mixing_stat(g0.B),
        })
    return starts, meta


def rewire_bipartite_weighted_mcmc(
    graph: BipartiteMemoryGraph,
    rng: np.random.Generator,
    *,
    swaps_factor: int = NULL_SWAPS_FACTOR,
    checkpoints: tuple[int, ...] = NULL_CHECKPOINTS,
) -> tuple[BipartiteMemoryGraph, RewireDrawDiagnostics]:
    """Null Model 2: Bipartite node-weighted-degree-preserving unit-stub swap MCMC.

    Requires integer non-negative weights (TF or binary). Expands into M = sum(B)
    unit half-edges and performs bipartite stub swaps preserving EVERY node's
    weighted degree d_v identically (max |d_rew - d| == 0).
    """
    B_coo = graph.B.tocoo()
    if B_coo.nnz == 0:
        diag = RewireDrawDiagnostics(
            null_type="bipartite_weighted",
            acceptance_rate=0.0,
            n_attempts=0,
            n_accepted=0,
            max_unw_deg_dev=0,
            mean_unw_deg_dev=0.0,
            max_wgt_deg_dev=0.0,
            mean_wgt_deg_dev=0.0,
            retention_curve={str(c): 1.0 for c in checkpoints},
            final_edge_retention=1.0,
            trace_proj_stat=0.0,
        )
        return graph, diag

    w_int = np.rint(B_coo.data).astype(np.int64)
    if float(np.max(np.abs(B_coo.data - w_int))) > 1e-9:
        raise ValueError("Weighted bipartite stub-swap null requires integer TF/binary edge weights.")

    orig_edges = {(int(B_coo.row[k]), int(B_coo.col[k])) for k in range(B_coo.nnz)}
    u_stubs = np.repeat(B_coo.row.astype(np.int64), w_int)
    e_stubs = np.repeat(B_coo.col.astype(np.int64), w_int)
    M = len(u_stubs)
    if M < 4:
        diag = RewireDrawDiagnostics(
            null_type="bipartite_weighted",
            acceptance_rate=0.0,
            n_attempts=0,
            n_accepted=0,
            max_unw_deg_dev=0,
            mean_unw_deg_dev=0.0,
            max_wgt_deg_dev=0.0,
            mean_wgt_deg_dev=0.0,
            retention_curve={str(c): 1.0 for c in checkpoints},
            final_edge_retention=1.0,
            trace_proj_stat=_bipartite_proj_mixing_stat(graph.B),
        )
        return graph, diag

    attempts = int(swaps_factor * M)
    cp_steps = {int(c * M): str(c) for c in checkpoints if c <= swaps_factor}
    retention_curve: dict[str, float] = {}

    i1_arr = rng.integers(0, M, size=attempts)
    i2_arr = rng.integers(0, M, size=attempts)
    accepted = 0

    for step in range(attempts):
        i1 = int(i1_arr[step])
        i2 = int(i2_arr[step])
        if i1 != i2:
            u1 = u_stubs[i1]
            u2 = u_stubs[i2]
            e1 = e_stubs[i1]
            e2 = e_stubs[i2]
            if u1 != u2 and e1 != e2:
                e_stubs[i1] = e2
                e_stubs[i2] = e1
                accepted += 1
        step1 = step + 1
        if step1 in cp_steps:
            cur_set = set(zip(u_stubs.tolist(), e_stubs.tolist()))
            retention_curve[cp_steps[step1]] = _edge_retention_unweighted(orig_edges, cur_set)

    # Aggregate parallel stubs into integer bipartite edge weights B_rew
    B_rew = sparse.csr_matrix(
        (np.ones(M, dtype=np.float64), (u_stubs, e_stubs)),
        shape=(graph.n_utt, graph.n_ent),
        dtype=np.float64,
    )
    B_rew.sum_duplicates()
    g_rew = build_bipartite_graph_from_matrix(
        sample_id=graph.sample_id,
        entities=graph.entities,
        B=B_rew,
        weight_mode=graph.weight_mode,
    )
    assert_strict_bipartite_invariants(g_rew)

    unw_dev = np.abs(g_rew.deg_unw - graph.deg_unw)
    wgt_dev = np.abs(g_rew.deg_w - graph.deg_w)
    max_wgt = float(np.max(wgt_dev))
    if max_wgt > 1e-9:
        raise AssertionError(f"Weighted null violated weighted degree conservation: max_dev={max_wgt}")

    final_edges = set(zip(u_stubs.tolist(), e_stubs.tolist()))
    final_ret = _edge_retention_unweighted(orig_edges, final_edges)
    diag = RewireDrawDiagnostics(
        null_type="bipartite_weighted",
        acceptance_rate=float(accepted / max(1, attempts)),
        n_attempts=attempts,
        n_accepted=accepted,
        max_unw_deg_dev=int(np.max(unw_dev)),
        mean_unw_deg_dev=float(np.mean(unw_dev)),
        max_wgt_deg_dev=max_wgt,
        mean_wgt_deg_dev=float(np.mean(wgt_dev)),
        retention_curve=retention_curve,
        final_edge_retention=final_ret,
        trace_proj_stat=_bipartite_proj_mixing_stat(g_rew.B),
    )
    return g_rew, diag


def sample_bipartite_weighted_iid_config(
    graph: BipartiteMemoryGraph,
    rng: np.random.Generator,
) -> tuple[BipartiteMemoryGraph, float]:
    """Exact i.i.d. draw from the bipartite stub-configuration model (zero burn-in).

    Mathematically equivalent to the stationary distribution of `rewire_bipartite_weighted_mcmc`
    (Fisher-Yates / multivariate hypergeometric contingency table distribution).
    """
    B_coo = graph.B.tocoo()
    if B_coo.nnz == 0:
        return graph, 0.0
    w_int = np.rint(B_coo.data).astype(np.int64)
    if float(np.max(np.abs(B_coo.data - w_int))) > 1e-9:
        raise ValueError("Weighted bipartite i.i.d. stub-configuration null requires integer weights.")
    u_stubs = np.repeat(B_coo.row.astype(np.int64), w_int)
    e_stubs = np.repeat(B_coo.col.astype(np.int64), w_int)
    e_perm = rng.permutation(e_stubs)
    B_rew = sparse.csr_matrix(
        (np.ones(len(u_stubs), dtype=np.float64), (u_stubs, e_perm)),
        shape=(graph.n_utt, graph.n_ent),
        dtype=np.float64,
    )
    B_rew.sum_duplicates()
    g_rew = build_bipartite_graph_from_matrix(
        sample_id=graph.sample_id,
        entities=graph.entities,
        B=B_rew,
        weight_mode=graph.weight_mode,
    )
    return g_rew, _bipartite_proj_mixing_stat(g_rew.B)


def sample_bipartite_weighted_iid_with_diagnostics(
    graph: BipartiteMemoryGraph,
    rng: np.random.Generator,
    *,
    orig_edges_ref: set[tuple[int, int]] | None = None,
) -> tuple[BipartiteMemoryGraph, RewireDrawDiagnostics]:
    """Exact i.i.d. weighted bipartite draw with full degree-conservation diagnostics."""
    B_coo = graph.B.tocoo()
    if B_coo.nnz == 0:
        diag = RewireDrawDiagnostics(
            null_type="bipartite_weighted_iid",
            acceptance_rate=1.0,
            n_attempts=0,
            n_accepted=0,
            max_unw_deg_dev=0,
            mean_unw_deg_dev=0.0,
            max_wgt_deg_dev=0.0,
            mean_wgt_deg_dev=0.0,
            retention_curve={"iid": 1.0},
            final_edge_retention=1.0,
            trace_proj_stat=0.0,
            max_utt_wgt_deg_dev=0.0,
            max_ent_wgt_deg_dev=0.0,
        )
        return graph, diag

    ref_edges = (
        {(int(B_coo.row[k]), int(B_coo.col[k])) for k in range(B_coo.nnz)}
        if orig_edges_ref is None
        else orig_edges_ref
    )
    g_rew, proj_stat = sample_bipartite_weighted_iid_config(graph, rng)
    assert_strict_bipartite_invariants(g_rew)

    unw_dev = np.abs(g_rew.deg_unw - graph.deg_unw)
    wgt_dev = np.abs(g_rew.deg_w - graph.deg_w)
    max_wgt = float(np.max(wgt_dev))
    utt_wgt_dev = float(np.max(wgt_dev[: graph.n_utt])) if graph.n_utt > 0 else 0.0
    ent_wgt_dev = float(np.max(wgt_dev[graph.n_utt :])) if graph.n_ent > 0 else 0.0
    if max_wgt > 1e-9:
        raise AssertionError(f"Weighted i.i.d. null violated weighted degree conservation: max_dev={max_wgt}")

    b_rew_coo = g_rew.B.tocoo()
    final_edges = {(int(b_rew_coo.row[k]), int(b_rew_coo.col[k])) for k in range(b_rew_coo.nnz)}
    final_ret = _edge_retention_unweighted(ref_edges, final_edges)
    diag = RewireDrawDiagnostics(
        null_type="bipartite_weighted_iid",
        acceptance_rate=1.0,
        n_attempts=int(np.sum(np.rint(B_coo.data).astype(np.int64))),
        n_accepted=int(np.sum(np.rint(B_coo.data).astype(np.int64))),
        max_unw_deg_dev=int(np.max(unw_dev)),
        mean_unw_deg_dev=float(np.mean(unw_dev)),
        max_wgt_deg_dev=max_wgt,
        mean_wgt_deg_dev=float(np.mean(wgt_dev)),
        retention_curve={"iid": final_ret},
        final_edge_retention=final_ret,
        trace_proj_stat=proj_stat,
        max_utt_wgt_deg_dev=utt_wgt_dev,
        max_ent_wgt_deg_dev=ent_wgt_dev,
    )
    return g_rew, diag


# =============================================================================
# Chain Mixing & Monte Carlo Precision Diagnostics
# =============================================================================


def compute_split_rhat(chains: np.ndarray) -> float:
    """Compute Gelman-Rubin split-Rhat on shape (n_chains, n_samples_per_chain)."""
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 4:
        return float("nan")
    half = arr.shape[1] // 2
    split = np.vstack([arr[:, :half], arr[:, half : 2 * half]])
    m_c, n_s = split.shape
    chain_means = split.mean(axis=1)
    chain_vars = split.var(axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    B = float(n_s * np.var(chain_means, ddof=1))
    if W <= 1e-18:
        return 1.0 if B <= 1e-18 else float("inf")
    var_hat = ((n_s - 1.0) / n_s) * W + (1.0 / n_s) * B
    return float(np.sqrt(max(var_hat / W, 1.0)))


def compute_lag1_autocorr_and_ess(seq: np.ndarray) -> tuple[float, float]:
    """Compute lag-1 autocorrelation rho_1 and Geyer initial-positive-sequence ESS."""
    x = np.asarray(seq, dtype=np.float64)
    n = len(x)
    if n < 3:
        return 0.0, float(n)
    xc = x - float(np.mean(x))
    denom = float(np.dot(xc, xc))
    if denom <= 1e-18:
        return 0.0, float(n)
    acov = _chain_autocovariance_fft(xc)
    rho = acov / acov[0]
    rho1 = float(rho[1]) if n > 1 else 0.0
    tau = _geyer_ips_tau(rho)
    ess = float(n / max(tau, 1.0))
    return rho1, min(float(n), max(1.0, ess))


def _chain_autocovariance_fft(xc: np.ndarray) -> np.ndarray:
    """Biased sample autocovariance gamma_k = (1/n) sum_{t=0}^{n-1-k} xc_t xc_{t+k} via FFT."""
    n = len(xc)
    n_fft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, n=n_fft)
    acov = np.fft.irfft(f * np.conjugate(f), n=n_fft)[:n] / float(n)
    return acov


def _geyer_ips_tau(rho: np.ndarray) -> float:
    """Geyer (1992) Initial Positive Sequence (monotone envelope) integrated autocorrelation time.

    Computes consecutive lag pairs P_m = rho_{2m} + rho_{2m+1} (m >= 0, with rho_0 = 1),
    truncates at the first non-positive pair, applies monotone non-increasing envelope
    (Geyer IMSE), and returns tau = -1 + 2 * sum_{m=0}^{M} P_m_tilde.
    """
    n = len(rho)
    if n < 2:
        return 1.0
    max_pairs = n // 2
    pair_sums: list[float] = []
    for m in range(max_pairs):
        p_m = float(rho[2 * m] + rho[2 * m + 1])
        if p_m <= 0.0:
            break
        pair_sums.append(p_m)
    if not pair_sums:
        return 1.0
    # Geyer Initial Monotone Sequence (conservative non-increasing pair envelope)
    mono: list[float] = [pair_sums[0]]
    for val in pair_sums[1:]:
        mono.append(min(mono[-1], val))
    tau = -1.0 + 2.0 * float(sum(mono))
    return float(max(tau, 1e-9))


def compute_multichain_mixing_summary(
    chains: np.ndarray,
    *,
    stat_name: str,
) -> dict[str, Any]:
    """Comprehensive multi-chain MCMC diagnostic (Gelman-Rubin split-Rhat + BDA3/Vehtari
    multi-chain Geyer IPS ESS + between-chain discrepancy + multi-lag autocorrelations).

    Parameters
    ----------
    chains : ndarray of shape (n_chains, n_post_burn_draws_per_chain)
    """
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 4:
        return {
            "stat_name": stat_name,
            "n_chains": int(arr.shape[0]) if arr.ndim == 2 else 0,
            "n_per_chain": int(arr.shape[1]) if arr.ndim == 2 else 0,
            "n_s_split": 0,
            "split_rhat": float("nan"),
            "geyer_ips_ess_total": float("nan"),
            "geyer_ips_tau": float("nan"),
            "mean_lag1_autocorr": float("nan"),
            "mean_lag2_autocorr": float("nan"),
            "mean_lag5_autocorr": float("nan"),
            "chain_means": [],
            "between_chain_mean_range": float("nan"),
            "between_chain_mean_sd": float("nan"),
            "within_chain_sd_mean": float("nan"),
            "overall_mean": float("nan"),
            "overall_sd": float("nan"),
        }

    m_chains, n_per = arr.shape
    n_s_split = n_per // 2
    rhat = compute_split_rhat(arr)

    chain_means = arr.mean(axis=1)
    chain_vars = arr.var(axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    B = float(n_per * np.var(chain_means, ddof=1))
    var_plus = ((n_per - 1.0) / n_per) * W + (1.0 / n_per) * B

    # Per-chain autocovariances via FFT (BDA3 §11.5 / Vehtari et al. 2021)
    acovs = np.zeros((m_chains, n_per), dtype=np.float64)
    per_chain_rho1: list[float] = []
    per_chain_rho2: list[float] = []
    per_chain_rho5: list[float] = []
    for c in range(m_chains):
        xc = arr[c] - chain_means[c]
        ac = _chain_autocovariance_fft(xc)
        acovs[c] = ac
        if ac[0] > 1e-18:
            per_chain_rho1.append(float(ac[1] / ac[0]) if n_per > 1 else 0.0)
            per_chain_rho2.append(float(ac[2] / ac[0]) if n_per > 2 else 0.0)
            per_chain_rho5.append(float(ac[5] / ac[0]) if n_per > 5 else 0.0)
        else:
            per_chain_rho1.append(0.0)
            per_chain_rho2.append(0.0)
            per_chain_rho5.append(0.0)

    mean_acov = np.mean(acovs, axis=0)
    if var_plus <= 1e-18:
        tau_multi = 1.0
        ess_multi = float(m_chains * n_per)
        combined_rho = np.zeros(n_per, dtype=np.float64)
        combined_rho[0] = 1.0
    else:
        # Combined multi-chain autocorrelation rho_hat_t = 1 - (W - mean_acov_t) / var_plus
        combined_rho = 1.0 - (W - mean_acov) / var_plus
        combined_rho[0] = 1.0
        tau_multi = _geyer_ips_tau(combined_rho)
        ess_multi = float((m_chains * n_per) / max(tau_multi, 1.0))
        ess_multi = min(float(m_chains * n_per), max(1.0, ess_multi))

    return {
        "stat_name": stat_name,
        "n_chains": int(m_chains),
        "n_per_chain": int(n_per),
        "n_s_split": int(n_s_split),
        "split_rhat": float(rhat),
        "geyer_ips_ess_total": float(ess_multi),
        "geyer_ips_tau": float(tau_multi),
        "combined_lag1_autocorr": float(combined_rho[1]) if n_per > 1 else 0.0,
        "combined_lag2_autocorr": float(combined_rho[2]) if n_per > 2 else 0.0,
        "combined_lag5_autocorr": float(combined_rho[5]) if n_per > 5 else 0.0,
        "mean_lag1_autocorr": float(np.mean(per_chain_rho1)),
        "mean_lag2_autocorr": float(np.mean(per_chain_rho2)),
        "mean_lag5_autocorr": float(np.mean(per_chain_rho5)),
        "chain_means": [float(v) for v in chain_means],
        "between_chain_mean_range": float(np.max(chain_means) - np.min(chain_means)),
        "between_chain_mean_sd": float(np.std(chain_means, ddof=1)),
        "within_chain_sd_mean": float(np.sqrt(max(W, 0.0))),
        "overall_mean": float(np.mean(arr)),
        "overall_sd": float(np.std(arr, ddof=1)),
    }


def run_chain_mixing_diagnostic(
    graph: BipartiteMemoryGraph,
    null_type: str,
    rng: np.random.Generator,
    *,
    n_chains: int = 4,
    n_steps_per_chain: int = 40,
    burnin_factor: int = 20,
    step_factor: int = 5,
) -> dict[str, Any]:
    """Run overdispersed multi-chain sequential mixing diagnostic (n_s >= 20).

    For `bipartite_unweighted`, initializes `n_chains` overdispersed chains inside the
    exact reachable subspace, burns in each by `burnin_factor * |E|` swaps, and collects
    `n_steps_per_chain` post-burn-in thinned draws separated by `step_factor * |E|` swaps
    (yielding split half-chain length `n_s = n_steps_per_chain // 2 >= 20`).
    """
    B_coo = graph.B.tocoo()
    orig_edges = {(int(B_coo.row[k]), int(B_coo.col[k])) for k in range(B_coo.nnz)}
    traces = np.zeros((n_chains, n_steps_per_chain), dtype=np.float64)

    if null_type == "bipartite_unweighted":
        starts, init_meta = init_overdispersed_unweighted_chains(graph, rng, n_chains=n_chains)
        for c_idx in range(n_chains):
            cur_g, _ = rewire_bipartite_unweighted_mcmc(
                starts[c_idx],
                rng,
                swaps_factor=burnin_factor,
                checkpoints=(burnin_factor,),
                orig_edges_ref=orig_edges,
            )
            for s_idx in range(n_steps_per_chain):
                cur_g, d = rewire_bipartite_unweighted_mcmc(
                    cur_g,
                    rng,
                    swaps_factor=step_factor,
                    checkpoints=(step_factor,),
                    orig_edges_ref=orig_edges,
                )
                traces[c_idx, s_idx] = d.trace_proj_stat
    else:
        init_meta = [{"chain_idx": c, "init_strategy": "orig_anchored"} for c in range(n_chains)]
        for c_idx in range(n_chains):
            cur_g, _ = rewire_bipartite_weighted_mcmc(
                graph, rng, swaps_factor=burnin_factor, checkpoints=(burnin_factor,)
            )
            for s_idx in range(n_steps_per_chain):
                cur_g, d = rewire_bipartite_weighted_mcmc(
                    cur_g, rng, swaps_factor=step_factor, checkpoints=(step_factor,)
                )
                traces[c_idx, s_idx] = d.trace_proj_stat

    msum = compute_multichain_mixing_summary(traces, stat_name="proj_2hop_energy")
    rhat = msum["split_rhat"]
    out: dict[str, Any] = {
        "null_type": null_type,
        "n_chains": n_chains,
        "burnin_factor": burnin_factor,
        "steps_per_chain": n_steps_per_chain,
        "n_s_split": msum["n_s_split"],
        "step_factor": step_factor,
        "init_meta": init_meta,
        "split_rhat": rhat,
        "mean_lag1_autocorr": msum["mean_lag1_autocorr"],
        "total_ess_post_burn": msum["geyer_ips_ess_total"],
        "geyer_ips_tau": msum["geyer_ips_tau"],
        "between_chain_mean_range": msum["between_chain_mean_range"],
        "between_chain_mean_sd": msum["between_chain_mean_sd"],
        "orig_proj_stat": _bipartite_proj_mixing_stat(graph.B),
        "post_burn_mean_proj_stat": msum["overall_mean"],
        "post_burn_sd_proj_stat": msum["overall_sd"],
        "proj_stat_summary": msum,
    }

    if null_type == "bipartite_weighted":
        iid_stats = [sample_bipartite_weighted_iid_config(graph, rng)[1] for _ in range(40)]
        out["iid_config_mean_proj_stat"] = float(np.mean(iid_stats))
        out["iid_config_sd_proj_stat"] = float(np.std(iid_stats, ddof=1))
        z_diff = abs(out["post_burn_mean_proj_stat"] - out["iid_config_mean_proj_stat"]) / max(
            1e-12, out["iid_config_sd_proj_stat"]
        )
        out["mcmc_vs_iid_z_diff"] = float(z_diff)

    out["mixing_confirmed"] = bool(np.isfinite(rhat) and rhat <= NULL_RHAT_MAX)
    return out


def summarize_null_draws_diagnostics(
    draw_diags: list[RewireDrawDiagnostics],
    per_draw_metric: np.ndarray,
    mixing_diag: dict[str, Any],
    *,
    mc_se_target: float,
) -> dict[str, Any]:
    """Summarize acceptance, degree conservation, retention curve, MC SE, and approx flag."""
    R = len(draw_diags)
    mc_mean = float(np.mean(per_draw_metric)) if R > 0 else 0.0
    mc_sd = float(np.std(per_draw_metric, ddof=1)) if R > 1 else 0.0
    mc_se = float(mc_sd / np.sqrt(R)) if R > 1 else float("inf")

    # Average retention curve across draws
    cp_keys = sorted(draw_diags[0].retention_curve.keys(), key=lambda x: int(x)) if R > 0 else []
    avg_ret_curve = {
        k: float(np.mean([d.retention_curve[k] for d in draw_diags if k in d.retention_curve]))
        for k in cp_keys
    }
    # Check whether retention curve plateaued between last two checkpoints (change <= 0.015)
    if len(cp_keys) >= 2:
        ret_delta_tail = abs(avg_ret_curve[cp_keys[-1]] - avg_ret_curve[cp_keys[-2]])
        ret_plateaued = bool(ret_delta_tail <= 0.015)
    else:
        ret_delta_tail = float("nan")
        ret_plateaued = False

    mixing_ok = bool(mixing_diag.get("mixing_confirmed", False))
    mc_se_ok = bool(mc_se <= mc_se_target)
    is_approx = not (mixing_ok and mc_se_ok and ret_plateaued)

    return {
        "null_type": draw_diags[0].null_type if R > 0 else "unknown",
        "n_draws": R,
        "mean_acceptance_rate": float(np.mean([d.acceptance_rate for d in draw_diags])) if R > 0 else 0.0,
        "max_unw_deg_dev": int(max(d.max_unw_deg_dev for d in draw_diags)) if R > 0 else 0,
        "mean_unw_deg_dev": float(np.mean([d.mean_unw_deg_dev for d in draw_diags])) if R > 0 else 0.0,
        "max_wgt_deg_dev": float(max(d.max_wgt_deg_dev for d in draw_diags)) if R > 0 else 0.0,
        "mean_wgt_deg_dev": float(np.mean([d.mean_wgt_deg_dev for d in draw_diags])) if R > 0 else 0.0,
        "avg_retention_curve": avg_ret_curve,
        "retention_tail_delta": ret_delta_tail,
        "retention_plateaued": ret_plateaued,
        "final_edge_retention": float(np.mean([d.final_edge_retention for d in draw_diags])) if R > 0 else 1.0,
        "mc_metric_mean": mc_mean,
        "mc_metric_sd": mc_sd,
        "mc_se": mc_se,
        "mc_se_meets_target": mc_se_ok,
        "mixing_diagnostic": mixing_diag,
        "is_approximate_null": is_approx,
        "status_label": "APPROXIMATE_NULL_MODEL" if is_approx else "MIXED_AND_PRECISION_VERIFIED",
    }
