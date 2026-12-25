"""Module B: Structural Identifiability & Empirical Applicability of Corollary 1.

Pipeline:
  Unmatched -> 5-obs. Caliper (Heterogeneous Operational [PRIMARY] & Original-Inspired [PARALLEL])
  -> WP* Caliper (Greedy vs Optimal Bipartite / Mean-Balanced, auditing mean Delta z_wp)
  -> Semantic-Disconnect (DIS: |z_sem(a*) - z_sem(b)| <= 0.25 SD)
  + Leave-One-Conversation-Out Topo-Log
  + TWO STRICTLY INDEPENDENT Bipartite Null Models:
      (1) Bipartite-Unweighted-Rewired (4-chain overdispersed MCMC, R_min=160 [n_s>=20] to R_max=640;
          preserves exact unweighted degree deg(v) and per-utterance incident weight multiset [d_u conserved,
          entity d_e drifts]; joint stopping gate on actual estimator MC SE <= 0.005 AND split-Rhat <= 1.05
          across structural + downstream win-rate traces; Geyer IPS ESS)
      (2) Bipartite-Weighted-Rewired (exact i.i.d. weighted half-edge permutation sampler proven
          equivalent to the stationary distribution of stub-swap MCMC; R_min=80 to R_max=640;
          preserves exact node weighted degree d_v on both partitions; gated on actual estimator MC SE <= 0.005)
"""
from __future__ import annotations

from typing import Any

import numpy as np

from exp4_hetero_agent_audit.bipartite_graph import BipartiteMemoryGraph
from exp4_hetero_agent_audit.config import (
    DIFFUSION_L,
    DIFFUSION_LAMBDA,
    DIS_SEM_CALIPER,
    HYBRID_W_GRAPH,
    HYBRID_W_SEM,
    NULL_CHECKPOINTS,
    NULL_MC_SE_TARGET,
    NULL_RHAT_MAX,
    NULL_SWAPS_FACTOR,
    SEED_MATCHING,
    SEED_NULL_UNW,
    SEED_NULL_WGT,
    TIE_TOL,
    TOST_PRIMARY_MARGIN,
    WP_MATCH_DEPTH,
    ZSCORE_VAR_EPS,
)
from exp4_hetero_agent_audit.data_loader import ConversationLabels, ConversationSignal
from exp4_hetero_agent_audit.matching import (
    HETERO_FEATURE_NAMES,
    ORIG_INSPIRED_FEATURE_NAMES,
    build_utterance_feature_matrix,
    compute_bipartite_wp_rank_z,
    compute_feature_smds,
    evaluate_topo_log_loco,
    match_single_probe_greedy,
    solve_optimal_bipartite_wp_matching,
    standardize_features_over_pool,
)
from exp4_hetero_agent_audit.null_models import (
    RewireDrawDiagnostics,
    _bipartite_proj_mixing_stat,
    compute_multichain_mixing_summary,
    init_overdispersed_unweighted_chains,
    rewire_bipartite_unweighted_mcmc,
    sample_bipartite_weighted_iid_with_diagnostics,
)
from exp4_hetero_agent_audit.operators import (
    bfs_distances_from_seed,
    pairwise_win_symmetric,
    score_hybrid_pool,
    walk_profile,
    zscore_on_pool,
)
from exp4_hetero_agent_audit.stats_cluster import (
    holm_bonferroni,
    summarize_cluster_inference,
)

# Stage 1B approved null ladders (strictly R >= 80; Rew-Unw starts at 160 = 4 chains x 40 draws -> n_s = 20)
NULL_WGT_IID_LADDER: tuple[int, ...] = (80, 160, 320, 640)
NULL_UNW_MCMC_LADDER: tuple[int, ...] = (160, 320, 640)
NULL_UNW_N_CHAINS: int = 4
NULL_UNW_THIN_FACTOR: int = 5
NULL_EST_BOOT_REPS: int = 500

CONFIRMATORY_C2_METHODS = (
    "graph_p",
    "query_seeded_ppr",
    "recv_norm_tau_utt",
    "hybrid_ppr",
    "hybrid_recv_norm_tau",
)

ALL_MODULE_B_METHODS = (
    "dense_contextual",
    "graph_p",
    "query_seeded_ppr",
    "recv_norm_p",
    "recv_norm_tau_utt",
    "hybrid_ppr",
    "hybrid_recv_norm_tau",
    "graph_rewired_unweighted",
    "graph_rewired_weighted",
    "hybrid_rewired_unweighted",
    "hybrid_rewired_weighted",
)


def _batch_score_graph_p_matrix(
    graph: BipartiteMemoryGraph,
    O_mat: np.ndarray,
    *,
    L: int = DIFFUSION_L,
    lam: float = DIFFUSION_LAMBDA,
) -> np.ndarray:
    """Exact batched Graph-P: sum_{l=1..L} lam^l (P^T)^l O_mat, returned on V_utt (n_utt x n_q)."""
    P_T = graph.P_T
    V = O_mat.copy()
    A = np.zeros_like(O_mat)
    for _ in range(L):
        V = lam * (P_T @ V)
        A += V
    return A[: graph.n_utt, :]


def _wr_from_diffs(diffs_1d: np.ndarray) -> float:
    """Vectorized label-symmetric win rate matching `pairwise_win_symmetric` identically."""
    if len(diffs_1d) == 0:
        return 0.5
    wins = (diffs_1d > TIE_TOL).astype(np.float64) + 0.5 * (np.abs(diffs_1d) <= TIE_TOL).astype(np.float64)
    return float(np.mean(wins))


def _estimator_mc_se_iid_bootstrap(
    diff_mat: np.ndarray,
    *,
    boot_reps: int = NULL_EST_BOOT_REPS,
    seed: int = SEED_NULL_WGT + 90001,
) -> dict[str, Any]:
    """Bootstrap MC SE of the actual score-averaging estimator WR(mean_r A_rew^{(r)})
    for i.i.d. null draws (`diff_mat` has shape (R, n_pairs))."""
    R, n_p = diff_mat.shape
    if R < 2 or n_p == 0:
        return {"point_wr": 0.5, "estimator_mc_se": float("inf"), "boot_reps": boot_reps}
    mean_diff = diff_mat.mean(axis=0)
    point_wr = _wr_from_diffs(mean_diff)
    rng_b = np.random.default_rng(seed)
    counts = rng_b.multinomial(R, np.full(R, 1.0 / R), size=boot_reps).astype(np.float64)
    boot_means = (counts @ diff_mat) / float(R)
    boot_wrs = np.mean(
        (boot_means > TIE_TOL).astype(np.float64) + 0.5 * (np.abs(boot_means) <= TIE_TOL).astype(np.float64),
        axis=1,
    )
    return {
        "point_wr": point_wr,
        "estimator_mc_se": float(np.std(boot_wrs, ddof=1)),
        "boot_reps": boot_reps,
        "method": "iid_draw_bootstrap_full_R",
    }


def _estimator_mc_se_mcmc_block_bootstrap(
    diff_chains: np.ndarray,
    *,
    boot_reps: int = NULL_EST_BOOT_REPS,
    seed: int = SEED_NULL_UNW + 90001,
) -> dict[str, Any]:
    """Circular moving-block bootstrap MC SE + independent 4-chain SE of the actual
    score-averaging estimator WR(mean_{c,t} A_rew^{(c,t)}) for multi-chain MCMC
    (`diff_chains` has shape (n_chains, L_per_chain, n_pairs))."""
    n_c, L, n_p = diff_chains.shape
    R = n_c * L
    if L < 2 or n_p == 0:
        return {
            "point_wr": 0.5,
            "estimator_mc_se": float("inf"),
            "between_chain_estimator_se": float("inf"),
            "per_chain_score_avg_wr": [],
            "block_len": 0,
            "boot_reps": boot_reps,
        }
    mean_diff = diff_chains.reshape(R, n_p).mean(axis=0)
    point_wr = _wr_from_diffs(mean_diff)

    # Independent per-chain score-averaged win rates (model-free cross-check)
    per_chain_wr = [_wr_from_diffs(diff_chains[c].mean(axis=0)) for c in range(n_c)]
    between_chain_est_se = float(np.std(per_chain_wr, ddof=1) / np.sqrt(n_c)) if n_c > 1 else float("inf")

    # Circular moving-block bootstrap within each chain at exact total draw count R = n_c * L
    blk = max(2, int(round(L ** (1.0 / 3.0))))
    n_blk = (L + blk - 1) // blk
    rng_b = np.random.default_rng(seed)
    boot_wrs = np.empty(boot_reps, dtype=np.float64)
    offsets = np.arange(blk, dtype=np.int64)[None, :]
    for b in range(boot_reps):
        acc = np.zeros(n_p, dtype=np.float64)
        for c in range(n_c):
            starts = rng_b.integers(0, L, size=n_blk)[:, None]
            idx = ((starts + offsets) % L).ravel()[:L]
            acc += diff_chains[c, idx, :].sum(axis=0)
        bm = acc / float(R)
        boot_wrs[b] = _wr_from_diffs(bm)

    return {
        "point_wr": point_wr,
        "estimator_mc_se": float(np.std(boot_wrs, ddof=1)),
        "between_chain_estimator_se": between_chain_est_se,
        "between_chain_estimator_range": float(max(per_chain_wr) - min(per_chain_wr)),
        "per_chain_score_avg_wr": per_chain_wr,
        "block_len": int(blk),
        "boot_reps": boot_reps,
        "method": "within_chain_circular_block_bootstrap_full_R",
    }


def _pair_wins_vec(s_a: np.ndarray, s_b: np.ndarray) -> np.ndarray:
    """Elementwise label-symmetric pairwise win matching `pairwise_win_symmetric` identically."""
    diff = s_a - s_b
    return (diff > TIE_TOL).astype(np.float64) + 0.5 * (np.abs(diff) <= TIE_TOL).astype(np.float64)


def _batch_hybrid_matrix(Z_sem_mat: np.ndarray, A_rew: np.ndarray) -> np.ndarray:
    """Exact vectorized column-wise pool-standardized hybrid matching `score_hybrid_pool`."""
    mu_g = A_rew.mean(axis=0, keepdims=True)
    sd_g = A_rew.std(axis=0, ddof=0, keepdims=True)
    ok = sd_g > ZSCORE_VAR_EPS
    safe_sd = np.where(ok, sd_g, 1.0)
    z_g = np.where(ok, (A_rew - mu_g) / safe_sd, 0.0)
    return HYBRID_W_SEM * Z_sem_mat + HYBRID_W_GRAPH * z_g


def _run_weighted_iid_null_for_conversation(
    graph: BipartiteMemoryGraph,
    O_mat: np.ndarray,
    Z_sem_mat: np.ndarray,
    targets: list[int],
    rand_negs: list[int],
    wp_pairs: list[tuple[int, int, int]],
    unique_pairs: list[tuple[int, int, int]],
    *,
    rng: np.random.Generator,
    adaptive_ladder: tuple[int, ...] = NULL_WGT_IID_LADDER,
    mc_se_target: float = NULL_MC_SE_TARGET,
    boot_seed_offset: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate exact i.i.d. weighted bipartite half-edge permutation draws (`Rew-Wgt`).

    Primary estimand (Option A1): expected per-draw null win rate E_{G'~Null}[WR(A(G'))]
    = (1/R) sum_{r=1}^R WR(A^{(r)}), which converges at O(1/sqrt(R)).
    Also retains legacy plugin score-averaged scores (bar{A}_R) and its non-convergence
    bootstrap MC SE strictly as a diagnostic comparison.
    """
    B_coo = graph.B.tocoo()
    orig_edges = {(int(B_coo.row[k]), int(B_coo.col[k])) for k in range(B_coo.nnz)}

    n_utt, n_q = graph.n_utt, O_mat.shape[1]
    t_unm = np.asarray(targets, dtype=np.int64)
    n_unm = np.asarray(rand_negs, dtype=np.int64)
    q_unm = np.arange(n_q, dtype=np.int64)

    wp_q = np.asarray([p[0] for p in wp_pairs], dtype=np.int64)
    wp_t = np.asarray([p[1] for p in wp_pairs], dtype=np.int64)
    wp_n = np.asarray([p[2] for p in wp_pairs], dtype=np.int64)

    up_q = np.asarray([p[0] for p in unique_pairs], dtype=np.int64)
    up_t = np.asarray([p[1] for p in unique_pairs], dtype=np.int64)
    up_n = np.asarray([p[2] for p in unique_pairs], dtype=np.int64)

    score_accum = np.zeros((n_utt, n_q), dtype=np.float64)
    pair_win_g_accum = np.zeros(len(unique_pairs), dtype=np.float64)
    pair_win_h_accum = np.zeros(len(unique_pairs), dtype=np.float64)

    draw_diags: list[RewireDrawDiagnostics] = []
    diffs_unm_list: list[np.ndarray] = []
    diffs_wp_list: list[np.ndarray] = []
    per_draw_unm_wr: list[float] = []
    per_draw_wp_wr: list[float] = []

    target_prev = 0
    plugin_unm_info: dict[str, Any] = {}
    plugin_wp_info: dict[str, Any] = {}
    mc_se_unm = float("inf")
    mc_se_wp = float("inf")
    ladder_history: list[dict[str, Any]] = []

    for target_R in adaptive_ladder:
        n_add = target_R - target_prev
        for _ in range(n_add):
            g_rew, d_diag = sample_bipartite_weighted_iid_with_diagnostics(
                graph, rng, orig_edges_ref=orig_edges
            )
            A_rew = _batch_score_graph_p_matrix(g_rew, O_mat)
            H_rew = _batch_hybrid_matrix(Z_sem_mat, A_rew)
            score_accum += A_rew
            draw_diags.append(d_diag)

            if len(unique_pairs) > 0:
                pair_win_g_accum += _pair_wins_vec(A_rew[up_t, up_q], A_rew[up_n, up_q])
                pair_win_h_accum += _pair_wins_vec(H_rew[up_t, up_q], H_rew[up_n, up_q])

            du = A_rew[t_unm, q_unm] - A_rew[n_unm, q_unm]
            diffs_unm_list.append(du)
            per_draw_unm_wr.append(_wr_from_diffs(du))

            if len(wp_q) > 0:
                dw = A_rew[wp_t, wp_q] - A_rew[wp_n, wp_q]
                diffs_wp_list.append(dw)
                per_draw_wp_wr.append(_wr_from_diffs(dw))
            else:
                diffs_wp_list.append(np.zeros(0, dtype=np.float64))
                per_draw_wp_wr.append(0.5)

        target_prev = target_R
        mc_se_unm = float(np.std(per_draw_unm_wr, ddof=1) / np.sqrt(target_R))
        mc_se_wp = float(np.std(per_draw_wp_wr, ddof=1) / np.sqrt(target_R)) if len(wp_q) > 0 else 0.0

        diff_unm_mat = np.vstack(diffs_unm_list)
        diff_wp_mat = np.vstack(diffs_wp_list) if len(wp_q) > 0 else np.zeros((target_R, 0), dtype=np.float64)
        plugin_unm_info = _estimator_mc_se_iid_bootstrap(
            diff_unm_mat, seed=SEED_NULL_WGT + 90001 + boot_seed_offset + target_R
        )
        plugin_wp_info = (
            _estimator_mc_se_iid_bootstrap(
                diff_wp_mat, seed=SEED_NULL_WGT + 95001 + boot_seed_offset + target_R
            )
            if len(wp_q) > 0
            else {"point_wr": 0.5, "estimator_mc_se": 0.0, "boot_reps": NULL_EST_BOOT_REPS}
        )

        ladder_history.append({
            "R": int(target_R),
            "expected_wr_mc_se_unmatched": mc_se_unm,
            "expected_wr_mc_se_wp_opt_bal": mc_se_wp,
            "legacy_plugin_mc_se_unmatched": plugin_unm_info["estimator_mc_se"],
            "legacy_plugin_mc_se_wp_opt_bal": plugin_wp_info["estimator_mc_se"],
        })

        # Primary Option A1 stopping gate: exact i.i.d. MC SE <= target on BOTH Unmatched & WP*
        if mc_se_unm <= mc_se_target and mc_se_wp <= mc_se_target:
            break

    R_final = len(draw_diags)
    max_wgt_dev = float(max(d.max_wgt_deg_dev for d in draw_diags)) if R_final > 0 else 0.0
    mc_se_primary_max = max(mc_se_unm, mc_se_wp)
    mc_se_ok = bool(mc_se_unm <= mc_se_target and mc_se_wp <= mc_se_target)
    is_approx = not (mc_se_ok and max_wgt_dev <= 1e-9)

    summary_diag: dict[str, Any] = {
        "null_type": "bipartite_weighted_iid",
        "primary_estimand": "expected_per_draw_win_rate: (1/R) sum_{r=1}^R WR(A^{(r)})",
        "sampler_mode": "exact_iid_weighted_half_edge_permutation",
        "target_distribution": (
            "Fisher-Yates / bipartite stub-configuration model "
            "P(B') = [prod_u r_u! prod_e c_e!] / [M! prod_{u,e} B'_{ue}!] "
            "(proven mathematically equivalent to Rew-Wgt stub-swap MCMC stationary distribution)."
        ),
        "n_draws": R_final,
        "r_min": int(adaptive_ladder[0]),
        "r_max": int(adaptive_ladder[-1]),
        "mean_acceptance_rate": 1.0,
        "max_unw_deg_dev": int(max(d.max_unw_deg_dev for d in draw_diags)) if R_final > 0 else 0,
        "mean_unw_deg_dev": float(np.mean([d.mean_unw_deg_dev for d in draw_diags])) if R_final > 0 else 0.0,
        "max_wgt_deg_dev": max_wgt_dev,
        "mean_wgt_deg_dev": float(np.mean([d.mean_wgt_deg_dev for d in draw_diags])) if R_final > 0 else 0.0,
        "final_edge_retention": float(np.mean([d.final_edge_retention for d in draw_diags])) if R_final > 0 else 1.0,
        "mc_se": float(mc_se_primary_max),
        "mc_se_unmatched": float(mc_se_unm),
        "mc_se_wp_opt_bal": float(mc_se_wp),
        "expected_wr_mean_unmatched": float(np.mean(per_draw_unm_wr)),
        "expected_wr_mean_wp_opt_bal": float(np.mean(per_draw_wp_wr)),
        "legacy_plugin_score_avg_diagnostic": {
            "point_wr_unmatched": float(plugin_unm_info["point_wr"]),
            "point_wr_wp_opt_bal": float(plugin_wp_info["point_wr"]),
            "bootstrap_mc_se_unmatched": float(plugin_unm_info["estimator_mc_se"]),
            "bootstrap_mc_se_wp_opt_bal": float(plugin_wp_info["estimator_mc_se"]),
            "non_convergence_note": (
                "Plugin WR(bar{A}_R) applies discontinuous sign indicator after averaging; "
                "on zero-expectation matched pairs its SE has irreducible floor ~0.5/sqrt(n_wp)."
            ),
        },
        "mc_se_meets_target": mc_se_ok,
        "mixing_diagnostic": {
            "null_type": "bipartite_weighted_iid",
            "is_exact_iid": True,
            "split_rhat": None,
            "total_ess_post_burn": float(R_final),
            "mean_lag1_autocorr": 0.0,
            "orig_proj_stat": float(_bipartite_proj_mixing_stat(graph.B)),
            "post_burn_mean_proj_stat": float(np.mean([d.trace_proj_stat for d in draw_diags])) if R_final > 0 else 0.0,
            "post_burn_sd_proj_stat": float(np.std([d.trace_proj_stat for d in draw_diags], ddof=1)) if R_final > 1 else 0.0,
            "mixing_confirmed": True,
        },
        "ladder_history": ladder_history,
        "is_approximate_null": is_approx,
        "status_label": "APPROXIMATE_NULL_MODEL" if is_approx else "EXACT_IID_PRECISION_VERIFIED",
    }

    mean_scores = score_accum / max(1, R_final)
    pair_win_g = {unique_pairs[i]: float(pair_win_g_accum[i] / max(1, R_final)) for i in range(len(unique_pairs))}
    pair_win_h = {unique_pairs[i]: float(pair_win_h_accum[i] / max(1, R_final)) for i in range(len(unique_pairs))}
    null_bundle = {
        "pair_win_graph": pair_win_g,
        "pair_win_hybrid": pair_win_h,
        "legacy_mean_scores": mean_scores,
    }
    return null_bundle, summary_diag


def _run_unweighted_multichain_mcmc_for_conversation(
    graph: BipartiteMemoryGraph,
    O_mat: np.ndarray,
    Z_sem_mat: np.ndarray,
    targets: list[int],
    rand_negs: list[int],
    wp_pairs: list[tuple[int, int, int]],
    unique_pairs: list[tuple[int, int, int]],
    *,
    rng: np.random.Generator,
    adaptive_ladder: tuple[int, ...] = NULL_UNW_MCMC_LADDER,
    n_chains: int = NULL_UNW_N_CHAINS,
    burnin_factor: int = NULL_SWAPS_FACTOR,
    thin_factor: int = NULL_UNW_THIN_FACTOR,
    checkpoints: tuple[int, ...] = NULL_CHECKPOINTS,
    mc_se_target: float = NULL_MC_SE_TARGET,
    rhat_max: float = NULL_RHAT_MAX,
    boot_seed_offset: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate unified 4-chain overdispersed MCMC draws for `Rew-Unw`.

    Preserves the exact unmodified `rewire_bipartite_unweighted_mcmc` transition kernel
    (exact unweighted degrees AND per-utterance incident weight multisets; d_u conserved,
    entity d_e drifts). Primary estimand (Option A1): expected per-draw null win rate
    E_{G'~Null}[WR(A(G'))] = (1/R) sum_{r=1}^R WR(A^{(r)}). Stops ONLY when BOTH:
      (1) Geyer-ESS-adjusted MC SE <= mc_se_target on BOTH Unmatched AND WP* Opt Mean-Balanced; AND
      (2) 4-chain split-Rhat <= rhat_max across ALL 3 monitored traces (2-hop projection energy,
          Unmatched win rate, WP* Opt Mean-Balanced win rate) with n_s >= 20.
    Retains legacy plugin WR(bar{A}_R) scores & block-bootstrap SE strictly for diagnostics.
    """
    B_coo = graph.B.tocoo()
    orig_edges = {(int(B_coo.row[k]), int(B_coo.col[k])) for k in range(B_coo.nnz)}

    n_utt, n_q = graph.n_utt, O_mat.shape[1]
    t_unm = np.asarray(targets, dtype=np.int64)
    n_unm = np.asarray(rand_negs, dtype=np.int64)
    q_unm = np.arange(n_q, dtype=np.int64)

    wp_q = np.asarray([p[0] for p in wp_pairs], dtype=np.int64)
    wp_t = np.asarray([p[1] for p in wp_pairs], dtype=np.int64)
    wp_n = np.asarray([p[2] for p in wp_pairs], dtype=np.int64)

    up_q = np.asarray([p[0] for p in unique_pairs], dtype=np.int64)
    up_t = np.asarray([p[1] for p in unique_pairs], dtype=np.int64)
    up_n = np.asarray([p[2] for p in unique_pairs], dtype=np.int64)

    # 1. Overdispersed initialization inside exact Rew-Unw reachable subspace
    chain_states, init_meta = init_overdispersed_unweighted_chains(graph, rng, n_chains=n_chains)

    # 2. Burn-in each chain using the exact unmodified Rew-Unw kernel
    burnin_diags: list[RewireDrawDiagnostics] = []
    for c in range(n_chains):
        g_burn, d_burn = rewire_bipartite_unweighted_mcmc(
            chain_states[c],
            rng,
            swaps_factor=burnin_factor,
            checkpoints=checkpoints,
            orig_edges_ref=orig_edges,
        )
        chain_states[c] = g_burn
        burnin_diags.append(d_burn)

    cp_keys = sorted(burnin_diags[0].retention_curve.keys(), key=lambda x: int(x))
    burnin_ret_curve = {k: float(burnin_diags[0].retention_curve[k]) for k in cp_keys}
    if len(cp_keys) >= 2:
        ret_delta_tail = abs(burnin_ret_curve[cp_keys[-1]] - burnin_ret_curve[cp_keys[-2]])
        ret_plateaued = bool(ret_delta_tail <= 0.015)
    else:
        ret_delta_tail = float("nan")
        ret_plateaued = False

    # 3. Collect post-burn-in thinned draws across all 4 chains along adaptive ladder
    score_accum = np.zeros((n_utt, n_q), dtype=np.float64)
    pair_win_g_accum = np.zeros(len(unique_pairs), dtype=np.float64)
    pair_win_h_accum = np.zeros(len(unique_pairs), dtype=np.float64)

    all_draw_diags: list[RewireDrawDiagnostics] = []
    proj_traces: list[list[float]] = [[] for _ in range(n_chains)]
    unm_wr_traces: list[list[float]] = [[] for _ in range(n_chains)]
    wp_wr_traces: list[list[float]] = [[] for _ in range(n_chains)]
    diffs_unm_chains: list[list[np.ndarray]] = [[] for _ in range(n_chains)]
    diffs_wp_chains: list[list[np.ndarray]] = [[] for _ in range(n_chains)]

    per_chain_prev = 0
    ladder_history: list[dict[str, Any]] = []
    plugin_unm_info: dict[str, Any] = {}
    plugin_wp_info: dict[str, Any] = {}
    mix_proj: dict[str, Any] = {}
    mix_unm: dict[str, Any] = {}
    mix_wp: dict[str, Any] = {}
    naive_se_unm = float("inf")
    naive_se_wp = float("inf")
    ess_adj_se_unm = float("inf")
    ess_adj_se_wp = float("inf")

    for target_R in adaptive_ladder:
        if target_R % n_chains != 0:
            raise ValueError(f"Rew-Unw ladder target_R={target_R} must be divisible by n_chains={n_chains}.")
        target_per_chain = target_R // n_chains
        n_add_per_chain = target_per_chain - per_chain_prev

        for c in range(n_chains):
            cur_g = chain_states[c]
            for _ in range(n_add_per_chain):
                cur_g, d_step = rewire_bipartite_unweighted_mcmc(
                    cur_g,
                    rng,
                    swaps_factor=thin_factor,
                    checkpoints=(thin_factor,),
                    orig_edges_ref=orig_edges,
                )
                A_rew = _batch_score_graph_p_matrix(cur_g, O_mat)
                H_rew = _batch_hybrid_matrix(Z_sem_mat, A_rew)
                score_accum += A_rew
                all_draw_diags.append(d_step)
                proj_traces[c].append(d_step.trace_proj_stat)

                if len(unique_pairs) > 0:
                    pair_win_g_accum += _pair_wins_vec(A_rew[up_t, up_q], A_rew[up_n, up_q])
                    pair_win_h_accum += _pair_wins_vec(H_rew[up_t, up_q], H_rew[up_n, up_q])

                du = A_rew[t_unm, q_unm] - A_rew[n_unm, q_unm]
                diffs_unm_chains[c].append(du)
                unm_wr_traces[c].append(_wr_from_diffs(du))

                if len(wp_q) > 0:
                    dw = A_rew[wp_t, wp_q] - A_rew[wp_n, wp_q]
                    diffs_wp_chains[c].append(dw)
                    wp_wr_traces[c].append(_wr_from_diffs(dw))
                else:
                    diffs_wp_chains[c].append(np.zeros(0, dtype=np.float64))
                    wp_wr_traces[c].append(0.5)
            chain_states[c] = cur_g

        per_chain_prev = target_per_chain

        proj_arr = np.asarray(proj_traces, dtype=np.float64)
        unm_arr = np.asarray(unm_wr_traces, dtype=np.float64)
        wp_arr = np.asarray(wp_wr_traces, dtype=np.float64)

        mix_proj = compute_multichain_mixing_summary(proj_arr, stat_name="proj_2hop_energy")
        mix_unm = compute_multichain_mixing_summary(unm_arr, stat_name="unmatched_wr")
        mix_wp = compute_multichain_mixing_summary(wp_arr, stat_name="wp_opt_bal_wr")

        flat_unm = unm_arr.ravel()
        flat_wp = wp_arr.ravel()
        naive_se_unm = float(np.std(flat_unm, ddof=1) / np.sqrt(target_R))
        naive_se_wp = float(np.std(flat_wp, ddof=1) / np.sqrt(target_R)) if len(wp_q) > 0 else 0.0
        ess_adj_se_unm = float(np.std(flat_unm, ddof=1) / np.sqrt(max(1.0, mix_unm["geyer_ips_ess_total"])))
        ess_adj_se_wp = (
            float(np.std(flat_wp, ddof=1) / np.sqrt(max(1.0, mix_wp["geyer_ips_ess_total"])))
            if len(wp_q) > 0
            else 0.0
        )

        # Retain legacy plugin WR(bar{A}_R) block-bootstrap SE strictly for diagnostics
        diff_unm_3d = np.stack([np.vstack(diffs_unm_chains[c]) for c in range(n_chains)], axis=0)
        plugin_unm_info = _estimator_mc_se_mcmc_block_bootstrap(
            diff_unm_3d, seed=SEED_NULL_UNW + 90001 + boot_seed_offset + target_R
        )
        if len(wp_q) > 0:
            diff_wp_3d = np.stack([np.vstack(diffs_wp_chains[c]) for c in range(n_chains)], axis=0)
            plugin_wp_info = _estimator_mc_se_mcmc_block_bootstrap(
                diff_wp_3d, seed=SEED_NULL_UNW + 95001 + boot_seed_offset + target_R
            )
        else:
            plugin_wp_info = {
                "point_wr": 0.5,
                "estimator_mc_se": 0.0,
                "between_chain_estimator_se": 0.0,
                "between_chain_estimator_range": 0.0,
                "per_chain_score_avg_wr": [0.5] * n_chains,
                "block_len": 0,
                "boot_reps": NULL_EST_BOOT_REPS,
            }

        rhats_all = [mix_proj["split_rhat"], mix_unm["split_rhat"], mix_wp["split_rhat"]]
        max_rhat = float(max(rhats_all)) if all(np.isfinite(rhats_all)) else float("inf")

        ladder_history.append({
            "R": int(target_R),
            "n_per_chain": int(target_per_chain),
            "n_s_split": int(target_per_chain // 2),
            "split_rhat_proj": mix_proj["split_rhat"],
            "split_rhat_unmatched_wr": mix_unm["split_rhat"],
            "split_rhat_wp_opt_bal_wr": mix_wp["split_rhat"],
            "max_split_rhat": max_rhat,
            "geyer_ess_proj": mix_proj["geyer_ips_ess_total"],
            "geyer_ess_unmatched_wr": mix_unm["geyer_ips_ess_total"],
            "geyer_ess_wp_opt_bal_wr": mix_wp["geyer_ips_ess_total"],
            "ess_adj_mc_se_unmatched": ess_adj_se_unm,
            "ess_adj_mc_se_wp_opt_bal": ess_adj_se_wp,
            "naive_mc_se_unmatched": naive_se_unm,
            "naive_mc_se_wp_opt_bal": naive_se_wp,
            "legacy_plugin_mc_se_unmatched": plugin_unm_info["estimator_mc_se"],
            "legacy_plugin_mc_se_wp_opt_bal": plugin_wp_info["estimator_mc_se"],
        })

        # Joint stopping gate (Option A1): ESS-adjusted MC SE <= target AND 4-chain split-Rhat <= rhat_max
        mc_se_gate = (ess_adj_se_unm <= mc_se_target) and (ess_adj_se_wp <= mc_se_target)
        rhat_gate = np.isfinite(max_rhat) and (max_rhat <= rhat_max)
        if mc_se_gate and rhat_gate:
            break

    R_final = len(all_draw_diags)
    rhats_final = [mix_proj["split_rhat"], mix_unm["split_rhat"], mix_wp["split_rhat"]]
    max_rhat_final = float(max(rhats_final)) if all(np.isfinite(rhats_final)) else float("inf")
    max_unw_dev = int(max(d.max_unw_deg_dev for d in all_draw_diags)) if R_final > 0 else 0
    max_utt_wgt_dev = float(max(d.max_utt_wgt_deg_dev for d in all_draw_diags)) if R_final > 0 else 0.0
    max_ent_wgt_dev = float(max(d.max_ent_wgt_deg_dev for d in all_draw_diags)) if R_final > 0 else 0.0

    mc_se_primary_max = max(ess_adj_se_unm, ess_adj_se_wp)
    mc_se_ok = bool(ess_adj_se_unm <= mc_se_target and ess_adj_se_wp <= mc_se_target)
    mixing_ok = bool(
        np.isfinite(max_rhat_final)
        and max_rhat_final <= rhat_max
        and mix_proj["n_s_split"] >= 20
        and np.isfinite(mix_proj["geyer_ips_ess_total"])
        and np.isfinite(mix_unm["geyer_ips_ess_total"])
        and np.isfinite(mix_wp["geyer_ips_ess_total"])
    )
    invariants_ok = bool(max_unw_dev == 0 and max_utt_wgt_dev <= 1e-9)
    is_approx = not (mixing_ok and mc_se_ok and ret_plateaued and invariants_ok)

    summary_diag: dict[str, Any] = {
        "null_type": "bipartite_unweighted",
        "primary_estimand": "expected_per_draw_win_rate: (1/R) sum_{r=1}^R WR(A^{(r)})",
        "sampler_mode": "4_chain_overdispersed_mcmc_unified_draws",
        "state_space_invariant_note": (
            "Samples the restricted subspace preserving exact unweighted degrees (max |Delta deg(v)| = 0) "
            "AND exact per-utterance incident edge-weight multiset (hence utterance weighted degree d_u is "
            "strictly conserved, max |Delta d_u| = 0, while entity weighted degree d_e drifts). Mixing "
            "diagnostics evaluate convergence strictly within this reachable subspace."
        ),
        "n_draws": R_final,
        "n_chains": n_chains,
        "n_per_chain": int(R_final // n_chains),
        "n_s_split": int(mix_proj["n_s_split"]),
        "r_min": int(adaptive_ladder[0]),
        "r_max": int(adaptive_ladder[-1]),
        "burnin_factor": int(burnin_factor),
        "thin_factor": int(thin_factor),
        "init_meta": init_meta,
        "mean_acceptance_rate": float(np.mean([d.acceptance_rate for d in all_draw_diags])) if R_final > 0 else 0.0,
        "max_unw_deg_dev": max_unw_dev,
        "mean_unw_deg_dev": float(np.mean([d.mean_unw_deg_dev for d in all_draw_diags])) if R_final > 0 else 0.0,
        "max_wgt_deg_dev": float(max(d.max_wgt_deg_dev for d in all_draw_diags)) if R_final > 0 else 0.0,
        "mean_wgt_deg_dev": float(np.mean([d.mean_wgt_deg_dev for d in all_draw_diags])) if R_final > 0 else 0.0,
        "max_utt_wgt_deg_dev": max_utt_wgt_dev,
        "max_ent_wgt_deg_dev": max_ent_wgt_dev,
        "burnin_retention_curve_chain0": burnin_ret_curve,
        "retention_tail_delta": ret_delta_tail,
        "retention_plateaued": ret_plateaued,
        "final_edge_retention": float(np.mean([d.final_edge_retention for d in all_draw_diags])) if R_final > 0 else 1.0,
        "mc_se": float(mc_se_primary_max),
        "mc_se_unmatched": float(ess_adj_se_unm),
        "mc_se_wp_opt_bal": float(ess_adj_se_wp),
        "naive_mc_se_unmatched": float(naive_se_unm),
        "naive_mc_se_wp_opt_bal": float(naive_se_wp),
        "expected_wr_mean_unmatched": float(mix_unm["overall_mean"]),
        "expected_wr_mean_wp_opt_bal": float(mix_wp["overall_mean"]),
        "legacy_plugin_score_avg_diagnostic": {
            "point_wr_unmatched": float(plugin_unm_info["point_wr"]),
            "point_wr_wp_opt_bal": float(plugin_wp_info["point_wr"]),
            "block_bootstrap_mc_se_unmatched": float(plugin_unm_info["estimator_mc_se"]),
            "block_bootstrap_mc_se_wp_opt_bal": float(plugin_wp_info["estimator_mc_se"]),
            "between_chain_plugin_se_unmatched": float(plugin_unm_info["between_chain_estimator_se"]),
            "between_chain_plugin_se_wp_opt_bal": float(plugin_wp_info["between_chain_estimator_se"]),
            "per_chain_score_avg_wr_wp_opt_bal": plugin_wp_info["per_chain_score_avg_wr"],
            "non_convergence_note": (
                "Plugin WR(bar{A}_R) applies discontinuous sign indicator after averaging; "
                "on zero-expectation matched pairs its SE has irreducible floor ~0.5/sqrt(n_wp)."
            ),
        },
        "mc_se_meets_target": mc_se_ok,
        "mixing_diagnostic": {
            "null_type": "bipartite_unweighted",
            "n_chains": n_chains,
            "n_per_chain": int(R_final // n_chains),
            "n_s_split": int(mix_proj["n_s_split"]),
            "split_rhat": max_rhat_final,
            "split_rhat_proj": mix_proj["split_rhat"],
            "split_rhat_unmatched_wr": mix_unm["split_rhat"],
            "split_rhat_wp_opt_bal_wr": mix_wp["split_rhat"],
            "mean_lag1_autocorr": mix_proj["mean_lag1_autocorr"],
            "total_ess_post_burn": mix_proj["geyer_ips_ess_total"],
            "geyer_ess_proj": mix_proj["geyer_ips_ess_total"],
            "geyer_ess_unmatched_wr": mix_unm["geyer_ips_ess_total"],
            "geyer_ess_wp_opt_bal_wr": mix_wp["geyer_ips_ess_total"],
            "traces": {
                "proj_2hop_energy": mix_proj,
                "unmatched_wr": mix_unm,
                "wp_opt_bal_wr": mix_wp,
            },
            "mixing_confirmed": mixing_ok,
        },
        "ladder_history": ladder_history,
        "is_approximate_null": is_approx,
        "status_label": "APPROXIMATE_NULL_MODEL" if is_approx else "MIXED_AND_PRECISION_VERIFIED",
    }

    mean_scores = score_accum / max(1, R_final)
    pair_win_g = {unique_pairs[i]: float(pair_win_g_accum[i] / max(1, R_final)) for i in range(len(unique_pairs))}
    pair_win_h = {unique_pairs[i]: float(pair_win_h_accum[i] / max(1, R_final)) for i in range(len(unique_pairs))}
    null_bundle = {
        "pair_win_graph": pair_win_g,
        "pair_win_hybrid": pair_win_h,
        "legacy_mean_scores": mean_scores,
    }
    return null_bundle, summary_diag


NULL_METHOD_NAMES = (
    "graph_rewired_unweighted",
    "graph_rewired_weighted",
    "hybrid_rewired_unweighted",
    "hybrid_rewired_weighted",
)


def _evaluate_stage_records(
    records: list[dict[str, Any]],
    neg_key: str,
    feat_neg_key: str,
    feature_names: tuple[str, ...],
    stage_label: str,
    *,
    null_bundles_by_conv: dict[str, dict[str, dict[str, Any]]],
    run_topo_log: bool = True,
    total_probes: int,
) -> dict[str, Any]:
    """Summarize one Module B matching stage across all G=10 conversations.

    Primary null columns (`methods[m]` for `m in NULL_METHOD_NAMES`) report the
    Option A1 expected per-draw null win rate E_{G'~Null}[WR(A(G'))] = (1/R) sum_r WR(A^{(r)}).
    Retained legacy plugin score-averaged null results WR(bar{A}_R) are stored alongside
    in `legacy_plugin_score_avg_nulls` strictly for transparent diagnostic comparison.
    """
    n_stage = len(records)
    if n_stage == 0:
        return {"stage": stage_label, "n_pairs": 0, "retention": 0.0, "g_eff": 0}

    convs = [r["sample_id"] for r in records]
    feats_pos = np.vstack([r["feat_pos"] for r in records])
    feats_neg = np.vstack([r[feat_neg_key] for r in records])
    feats_rand = np.vstack([r["feat_rand"] for r in records])

    smds = compute_feature_smds(feats_pos, feats_neg, feature_names)

    # Audit signed walk-profile skew Delta z_wp
    delta_wp_vals = [float(r[f"delta_wp_{neg_key}"]) for r in records if f"delta_wp_{neg_key}" in r]
    wp_skew_audit = {
        "mean_delta_z_wp": float(np.mean(delta_wp_vals)) if delta_wp_vals else None,
        "median_delta_z_wp": float(np.median(delta_wp_vals)) if delta_wp_vals else None,
        "sd_delta_z_wp": float(np.std(delta_wp_vals, ddof=1)) if len(delta_wp_vals) > 1 else None,
        "frac_positive": float(np.mean([v > 0 for v in delta_wp_vals])) if delta_wp_vals else None,
    }

    null_lookup_map = {
        "graph_rewired_unweighted": ("unweighted", "pair_win_graph"),
        "graph_rewired_weighted": ("weighted", "pair_win_graph"),
        "hybrid_rewired_unweighted": ("unweighted", "pair_win_hybrid"),
        "hybrid_rewired_weighted": ("weighted", "pair_win_hybrid"),
    }

    methods_res: dict[str, Any] = {}
    legacy_plugin_nulls: dict[str, Any] = {}

    for m_name in ALL_MODULE_B_METHODS:
        if m_name in null_lookup_map:
            n_kind, p_field = null_lookup_map[m_name]
            wins_expected = [
                null_bundles_by_conv[r["sample_id"]][n_kind][p_field][(r["qi"], r["target_idx"], r[neg_key])]
                for r in records
            ]
            methods_res[m_name] = summarize_cluster_inference(
                convs,
                wins_expected,
                null_value=0.5,
                estimand_name=f"ModB:{stage_label}:{m_name}:expected_per_draw_wr",
                tost_margin=TOST_PRIMARY_MARGIN,
            )
            # Also compute retained legacy plugin WR(bar{A}_R) strictly for diagnostic comparison
            wins_plugin = [
                pairwise_win_symmetric(
                    float(r["legacy_plugin_scores"][m_name][r["target_idx"]]),
                    float(r["legacy_plugin_scores"][m_name][r[neg_key]]),
                )
                for r in records
            ]
            legacy_plugin_nulls[m_name] = summarize_cluster_inference(
                convs,
                wins_plugin,
                null_value=0.5,
                estimand_name=f"ModB:{stage_label}:{m_name}:legacy_plugin_score_avg",
                tost_margin=TOST_PRIMARY_MARGIN,
            )
        else:
            wins = [
                pairwise_win_symmetric(
                    float(r["scores"][m_name][r["target_idx"]]),
                    float(r["scores"][m_name][r[neg_key]]),
                )
                for r in records
            ]
            methods_res[m_name] = summarize_cluster_inference(
                convs,
                wins,
                null_value=0.5,
                estimand_name=f"ModB:{stage_label}:{m_name}",
                tost_margin=TOST_PRIMARY_MARGIN,
            )

    # Within-stage Holm correction for Confirmatory C2 family (m = 5)
    c2_ps = [methods_res[m]["sign_flip_primary"]["p_two_sided_pooled"] for m in CONFIRMATORY_C2_METHODS]
    c2_holm = holm_bonferroni(c2_ps)
    for m, ph in zip(CONFIRMATORY_C2_METHODS, c2_holm):
        methods_res[m]["holm_adjusted_p_flip_c2"] = ph

    topo_res: dict[str, Any] | None = None
    if run_topo_log:
        t_convs, t_wins, t_meta = evaluate_topo_log_loco(convs, feats_pos, feats_neg, feats_rand)
        topo_res = summarize_cluster_inference(
            t_convs,
            t_wins,
            null_value=0.5,
            estimand_name=f"ModB:{stage_label}:topo_log_loco",
            tost_margin=TOST_PRIMARY_MARGIN,
        )
        topo_res["n_folds"] = t_meta["n_folds"]

    return {
        "stage": stage_label,
        "n_pairs": n_stage,
        "retention": float(n_stage / max(1, total_probes)),
        "smds": smds,
        "max_smd_below_010": bool(smds["max_smd"] < 0.10),
        "wp_skew_audit": wp_skew_audit,
        "topo_log_loco": topo_res,
        "methods": methods_res,
        "legacy_plugin_score_avg_nulls": legacy_plugin_nulls,
    }


def run_module_b_identifiability(
    signals: tuple[ConversationSignal, ...],
    labels: tuple[ConversationLabels, ...],
    graphs_by_conv: dict[str, BipartiteMemoryGraph],
    scored_by_conv: dict[str, dict[str, dict[str, Any]]],
    *,
    null_unw_ladder: tuple[int, ...] = NULL_UNW_MCMC_LADDER,
    null_wgt_ladder: tuple[int, ...] = NULL_WGT_IID_LADDER,
    null_swaps_factor: int = NULL_SWAPS_FACTOR,
    null_mc_se_target: float = NULL_MC_SE_TARGET,
    null_rhat_max: float = NULL_RHAT_MAX,
    seed: int = SEED_MATCHING,
) -> dict[str, Any]:
    """Run complete Module B audit across both observable suites and both bipartite nulls.

    RNG streams (`rng_match`, `rng_unw`, `rng_wgt`) are strictly isolated so that updating
    null-model sampling NEVER alters matching pairs or untouched operator scores.
    """
    rng_match = np.random.default_rng(seed)
    rng_unw = np.random.default_rng(SEED_NULL_UNW)
    rng_wgt = np.random.default_rng(SEED_NULL_WGT)

    # Step 1: Pre-select primary target index & deterministic random non-evidence negative
    # per QA (exact same RNG consumption order as baseline so untouched operators match 0.0000).
    probe_plan_by_conv: dict[str, list[dict[str, Any]]] = {}
    O_mat_by_conv: dict[str, np.ndarray] = {}
    Z_sem_mat_by_conv: dict[str, np.ndarray] = {}
    targets_by_conv: dict[str, list[int]] = {}
    rand_negs_by_conv: dict[str, list[int]] = {}

    for sig, lbl in zip(signals, labels):
        sid = sig.sample_id
        graph = graphs_by_conv[sid]
        n_utt = graph.n_utt
        utt_pool = np.arange(n_utt, dtype=np.int64)
        conv_sc = scored_by_conv[sid]

        q_list = list(lbl.qa_answerable)
        O_mat_by_conv[sid] = np.column_stack([conv_sc[q.qa_uid]["o_q"] for q in q_list])
        Z_sem_mat_by_conv[sid] = np.column_stack(
            [zscore_on_pool(conv_sc[q.qa_uid]["scores_utt"]["dense_contextual"], utt_pool)[0] for q in q_list]
        )
        targets: list[int] = []
        rand_negs: list[int] = []
        conv_plan: list[dict[str, Any]] = []

        for qi, q in enumerate(q_list):
            ev_set = set(q.evidence_turn_indices)
            t_idx = int(q.evidence_turn_indices[0])  # earliest evidence turn
            neg_pool = np.array([u for u in range(n_utt) if u not in ev_set], dtype=np.int64)
            r_neg = int(neg_pool[int(rng_match.integers(0, len(neg_pool)))])
            targets.append(t_idx)
            rand_negs.append(r_neg)
            conv_plan.append({
                "qi": qi,
                "qa_uid": q.qa_uid,
                "target_idx": t_idx,
                "neg_pool": neg_pool,
                "rand_neg": r_neg,
            })

        probe_plan_by_conv[sid] = conv_plan
        targets_by_conv[sid] = targets
        rand_negs_by_conv[sid] = rand_negs

    # Step 2: Build ALL deterministic matching records across BOTH suites BEFORE null sampling
    # (strictly deterministic, zero RNG calls, zero access to null scores) and collect every
    # unique (qi, target_idx, neg_idx) pair needed across all stages for exact per-draw averaging.
    suite_records_by_name: dict[str, list[dict[str, Any]]] = {}
    suite_meta_by_name: dict[str, dict[str, Any]] = {}
    unique_pairs_sets: dict[str, set[tuple[int, int, int]]] = {sig.sample_id: set() for sig in signals}
    primary_wp_pairs_by_conv: dict[str, list[tuple[int, int, int]]] = {sig.sample_id: [] for sig in signals}

    for suite_name, feat_names in (
        ("heterogeneous_operational", HETERO_FEATURE_NAMES),
        ("original_inspired", ORIG_INSPIRED_FEATURE_NAMES),
    ):
        all_records: list[dict[str, Any]] = []
        opt_matching_diags: dict[str, Any] = {}
        bfs_target_hist: dict[int, int] = {}

        for sig, _lbl in zip(signals, labels):
            sid = sig.sample_id
            graph = graphs_by_conv[sid]
            n_utt = graph.n_utt
            utt_pool = np.arange(n_utt, dtype=np.int64)
            conv_sc = scored_by_conv[sid]

            conv_records: list[dict[str, Any]] = []
            wp_eligible_indices: list[int] = []
            wp_eligible_cands: list[dict[str, Any]] = []

            for plan in probe_plan_by_conv[sid]:
                qi = plan["qi"]
                qa_uid = plan["qa_uid"]
                t_idx = plan["target_idx"]
                neg_pool = plan["neg_pool"]
                r_neg = plan["rand_neg"]

                sc_entry = conv_sc[qa_uid]
                o_q = sc_entry["o_q"]
                bfs_all = bfs_distances_from_seed(graph, o_q)
                bfs_utt = bfs_all[:n_utt]
                b_t = int(bfs_utt[t_idx])
                bfs_target_hist[b_t] = bfs_target_hist.get(b_t, 0) + 1

                feats = build_utterance_feature_matrix(sig, graph, bfs_all, suite=suite_name)
                fz = standardize_features_over_pool(feats)

                wp_full = walk_profile(graph, o_q, L=WP_MATCH_DEPTH)
                wp_z, active_hops = compute_bipartite_wp_rank_z(wp_full[:n_utt, :])

                m_greedy = match_single_probe_greedy(t_idx, neg_pool, fz, bfs_utt, wp_z)

                s_sem = sc_entry["scores_utt"]["dense_contextual"]
                z_sem, _ = zscore_on_pool(s_sem, utt_pool)

                rec: dict[str, Any] = {
                    "sample_id": sid,
                    "qi": qi,
                    "qa_uid": qa_uid,
                    "target_idx": t_idx,
                    "rand_neg": r_neg,
                    "caliper_5_ok": m_greedy["caliper_5_ok"],
                    "matched_5_neg": m_greedy["matched_5_neg"],
                    "wp_ok_greedy": m_greedy["wp_ok"],
                    "wp_greedy_neg": m_greedy["wp_greedy_neg"],
                    "wp_opt_neg": None,
                    "wp_opt_bal_neg": None,
                    "active_wp_hops": active_hops,
                    "feat_pos": feats[t_idx],
                    "feat_rand": feats[r_neg],
                    "feat_5": feats[m_greedy["matched_5_neg"]] if m_greedy["matched_5_neg"] is not None else None,
                    "feat_wp_greedy": feats[m_greedy["wp_greedy_neg"]] if m_greedy["wp_greedy_neg"] is not None else None,
                    "feat_wp_opt": None,
                    "feat_wp_opt_bal": None,
                    "feats_all_utt": feats,
                    "wp_z_all_utt": wp_z,
                    "z_sem_all_utt": z_sem,
                    "scores": dict(sc_entry["scores_utt"]),
                    "legacy_plugin_scores": {},
                    "delta_wp_rand_neg": float(np.mean(wp_z[t_idx] - wp_z[r_neg])),
                }
                unique_pairs_sets[sid].add((qi, t_idx, r_neg))
                if m_greedy["matched_5_neg"] is not None:
                    n5 = int(m_greedy["matched_5_neg"])
                    rec["delta_wp_matched_5_neg"] = float(np.mean(wp_z[t_idx] - wp_z[n5]))
                    rec["sem_gap_5"] = float(abs(z_sem[t_idx] - z_sem[n5]))
                    unique_pairs_sets[sid].add((qi, t_idx, n5))
                if m_greedy["wp_greedy_neg"] is not None:
                    ng = int(m_greedy["wp_greedy_neg"])
                    rec["delta_wp_wp_greedy_neg"] = float(np.mean(wp_z[t_idx] - wp_z[ng]))
                    rec["sem_gap_wp_greedy"] = float(abs(z_sem[t_idx] - z_sem[ng]))
                    unique_pairs_sets[sid].add((qi, t_idx, ng))

                if m_greedy["wp_ok"]:
                    wp_eligible_indices.append(len(conv_records))
                    wp_eligible_cands.append(m_greedy)

                conv_records.append(rec)

            # Solve conversation-level Optimal Bipartite WP* (unbalanced mu=0 AND mean-balanced)
            opt_raw_negs, opt_raw_diag = solve_optimal_bipartite_wp_matching(
                wp_eligible_cands, n_utt, mean_balance=False
            )
            opt_bal_negs, opt_bal_diag = solve_optimal_bipartite_wp_matching(
                wp_eligible_cands, n_utt, mean_balance=True
            )
            opt_matching_diags[sid] = {
                "n_wp_feasible": len(wp_eligible_cands),
                "optimal_unbalanced": opt_raw_diag,
                "optimal_mean_balanced": opt_bal_diag,
            }

            for loc_i, rec_i in enumerate(wp_eligible_indices):
                rec = conv_records[rec_i]
                qi = rec["qi"]
                t_idx = rec["target_idx"]
                wp_z = rec["wp_z_all_utt"]
                z_sem = rec["z_sem_all_utt"]
                feats = rec["feats_all_utt"]

                b_opt = opt_raw_negs[loc_i]
                if b_opt is not None:
                    b_opt_i = int(b_opt)
                    rec["wp_opt_neg"] = b_opt_i
                    rec["feat_wp_opt"] = feats[b_opt_i]
                    rec["delta_wp_wp_opt_neg"] = float(np.mean(wp_z[t_idx] - wp_z[b_opt_i]))
                    rec["sem_gap_wp_opt"] = float(abs(z_sem[t_idx] - z_sem[b_opt_i]))
                    unique_pairs_sets[sid].add((qi, t_idx, b_opt_i))

                b_bal = opt_bal_negs[loc_i]
                if b_bal is not None:
                    b_bal_i = int(b_bal)
                    rec["wp_opt_bal_neg"] = b_bal_i
                    rec["feat_wp_opt_bal"] = feats[b_bal_i]
                    rec["delta_wp_wp_opt_bal_neg"] = float(np.mean(wp_z[t_idx] - wp_z[b_bal_i]))
                    rec["sem_gap_wp_opt_bal"] = float(abs(z_sem[t_idx] - z_sem[b_bal_i]))
                    unique_pairs_sets[sid].add((qi, t_idx, b_bal_i))
                    if suite_name == "heterogeneous_operational":
                        primary_wp_pairs_by_conv[sid].append((qi, t_idx, b_bal_i))

            all_records.extend(conv_records)

        suite_records_by_name[suite_name] = all_records
        suite_meta_by_name[suite_name] = {
            "feature_names": list(feat_names),
            "target_bfs_distribution": {str(k): int(v) for k, v in sorted(bfs_target_hist.items())},
            "optimal_matching_diagnostics": opt_matching_diags,
        }

    # Step 3: Compute BOTH strictly independent bipartite null models per conversation
    null_unw_diags: dict[str, Any] = {}
    null_wgt_diags: dict[str, Any] = {}
    null_bundles_by_conv: dict[str, dict[str, dict[str, Any]]] = {}

    for c_idx, (sig, _lbl) in enumerate(zip(signals, labels)):
        sid = sig.sample_id
        graph = graphs_by_conv[sid]
        O_mat = O_mat_by_conv[sid]
        Z_sem_mat = Z_sem_mat_by_conv[sid]
        targets = targets_by_conv[sid]
        rand_negs = rand_negs_by_conv[sid]
        wp_pairs = primary_wp_pairs_by_conv[sid]
        u_pairs = sorted(unique_pairs_sets[sid])

        # Null Model 1: Bipartite Unweighted-Degree + Utterance-Weight-Multiset Preserving (4-chain MCMC)
        unw_bundle, unw_diag = _run_unweighted_multichain_mcmc_for_conversation(
            graph,
            O_mat,
            Z_sem_mat,
            targets,
            rand_negs,
            wp_pairs,
            u_pairs,
            rng=rng_unw,
            adaptive_ladder=null_unw_ladder,
            burnin_factor=null_swaps_factor,
            mc_se_target=null_mc_se_target,
            rhat_max=null_rhat_max,
            boot_seed_offset=c_idx * 1000,
        )
        null_unw_diags[sid] = unw_diag

        # Null Model 2: Bipartite Weighted-Degree Preserving (exact i.i.d. half-edge permutation)
        wgt_bundle, wgt_diag = _run_weighted_iid_null_for_conversation(
            graph,
            O_mat,
            Z_sem_mat,
            targets,
            rand_negs,
            wp_pairs,
            u_pairs,
            rng=rng_wgt,
            adaptive_ladder=null_wgt_ladder,
            mc_se_target=null_mc_se_target,
            boot_seed_offset=c_idx * 1000,
        )
        null_wgt_diags[sid] = wgt_diag

        null_bundles_by_conv[sid] = {
            "unweighted": unw_bundle,
            "weighted": wgt_bundle,
        }

    # Attach legacy plugin score-averaged vectors onto records strictly for diagnostic comparison
    for suite_name, all_records in suite_records_by_name.items():
        for rec in all_records:
            sid = rec["sample_id"]
            qi = rec["qi"]
            n_utt = graphs_by_conv[sid].n_utt
            utt_pool = np.arange(n_utt, dtype=np.int64)
            s_sem = rec["scores"]["dense_contextual"]
            s_rew_unw = null_bundles_by_conv[sid]["unweighted"]["legacy_mean_scores"][:, qi]
            s_rew_wgt = null_bundles_by_conv[sid]["weighted"]["legacy_mean_scores"][:, qi]
            s_hyb_unw, _ = score_hybrid_pool(s_sem, s_rew_unw, utt_pool)
            s_hyb_wgt, _ = score_hybrid_pool(s_sem, s_rew_wgt, utt_pool)
            rec["legacy_plugin_scores"] = {
                "graph_rewired_unweighted": s_rew_unw,
                "graph_rewired_weighted": s_rew_wgt,
                "hybrid_rewired_unweighted": s_hyb_unw,
                "hybrid_rewired_weighted": s_hyb_wgt,
            }

    # Step 4: Summarize all stages across BOTH observable suites
    suites_output: dict[str, Any] = {}
    for suite_name, feat_names in (
        ("heterogeneous_operational", HETERO_FEATURE_NAMES),
        ("original_inspired", ORIG_INSPIRED_FEATURE_NAMES),
    ):
        all_records = suite_records_by_name[suite_name]
        total_n = len(all_records)
        recs_5 = [r for r in all_records if r["caliper_5_ok"]]
        recs_5_dis = [r for r in recs_5 if r["sem_gap_5"] <= DIS_SEM_CALIPER]
        recs_wp_greedy = [r for r in all_records if r["wp_ok_greedy"]]
        recs_wp_greedy_dis = [r for r in recs_wp_greedy if r["sem_gap_wp_greedy"] <= DIS_SEM_CALIPER]
        recs_wp_opt = [r for r in all_records if r["wp_opt_neg"] is not None]
        recs_wp_opt_bal = [r for r in all_records if r["wp_opt_bal_neg"] is not None]
        recs_wp_opt_bal_dis = [r for r in recs_wp_opt_bal if r["sem_gap_wp_opt_bal"] <= DIS_SEM_CALIPER]

        suites_output[suite_name] = {
            **suite_meta_by_name[suite_name],
            "stages": {
                "unmatched": _evaluate_stage_records(
                    all_records, "rand_neg", "feat_rand", feat_names, "unmatched",
                    null_bundles_by_conv=null_bundles_by_conv, run_topo_log=True, total_probes=total_n,
                ),
                "caliper_5obs": _evaluate_stage_records(
                    recs_5, "matched_5_neg", "feat_5", feat_names, "caliper_5obs",
                    null_bundles_by_conv=null_bundles_by_conv, run_topo_log=True, total_probes=total_n,
                ),
                "caliper_5obs_dis": _evaluate_stage_records(
                    recs_5_dis, "matched_5_neg", "feat_5", feat_names, "caliper_5obs_dis",
                    null_bundles_by_conv=null_bundles_by_conv, run_topo_log=False, total_probes=total_n,
                ),
                "wp_greedy": _evaluate_stage_records(
                    recs_wp_greedy, "wp_greedy_neg", "feat_wp_greedy", feat_names, "wp_greedy",
                    null_bundles_by_conv=null_bundles_by_conv, run_topo_log=True, total_probes=total_n,
                ),
                "wp_greedy_dis": _evaluate_stage_records(
                    recs_wp_greedy_dis, "wp_greedy_neg", "feat_wp_greedy", feat_names, "wp_greedy_dis",
                    null_bundles_by_conv=null_bundles_by_conv, run_topo_log=False, total_probes=total_n,
                ),
                "wp_optimal_bipartite": _evaluate_stage_records(
                    recs_wp_opt, "wp_opt_neg", "feat_wp_opt", feat_names, "wp_optimal_bipartite",
                    null_bundles_by_conv=null_bundles_by_conv, run_topo_log=True, total_probes=total_n,
                ),
                "wp_optimal_mean_balanced": _evaluate_stage_records(
                    recs_wp_opt_bal, "wp_opt_bal_neg", "feat_wp_opt_bal", feat_names, "wp_optimal_mean_balanced",
                    null_bundles_by_conv=null_bundles_by_conv, run_topo_log=True, total_probes=total_n,
                ),
                "wp_optimal_mean_balanced_dis": _evaluate_stage_records(
                    recs_wp_opt_bal_dis, "wp_opt_bal_neg", "feat_wp_opt_bal", feat_names, "wp_optimal_mean_balanced_dis",
                    null_bundles_by_conv=null_bundles_by_conv, run_topo_log=False, total_probes=total_n,
                ),
            },
        }

    # Aggregate null model mixing/precision verdicts across G=10 conversations
    def _agg_null(diag_map: dict[str, Any], name: str) -> dict[str, Any]:
        ok_convs = sorted(cid for cid, d in diag_map.items() if not d["is_approximate_null"])
        approx_convs = sorted(cid for cid, d in diag_map.items() if d["is_approximate_null"])
        n_approx = len(approx_convs)
        rhats_valid = [
            d["mixing_diagnostic"]["split_rhat"]
            for d in diag_map.values()
            if d["mixing_diagnostic"].get("split_rhat") is not None
        ]
        out: dict[str, Any] = {
            "null_model_name": name,
            "primary_estimand": "expected_per_draw_win_rate: (1/R) sum_{r=1}^R WR(A^{(r)})",
            "n_conversations": len(diag_map),
            "n_ok": len(ok_convs),
            "n_marked_approximate": n_approx,
            "ok_conversations": ok_convs,
            "approx_conversations": approx_convs,
            "overall_status": (
                f"APPROXIMATE_NULL_ON_{n_approx}_OF_{len(diag_map)}_CONVS"
                if n_approx > 0
                else "ALL_10_CONVS_VERIFIED_OK"
            ),
            "mean_draws": float(np.mean([d["n_draws"] for d in diag_map.values()])),
            "mean_acceptance_rate": float(np.mean([d["mean_acceptance_rate"] for d in diag_map.values()])),
            "global_max_unw_deg_dev": int(max(d["max_unw_deg_dev"] for d in diag_map.values())),
            "global_max_wgt_deg_dev": float(max(d["max_wgt_deg_dev"] for d in diag_map.values())),
            "max_mc_se": float(max(d["mc_se"] for d in diag_map.values())),
            "max_mc_se_unmatched": float(max(d["mc_se_unmatched"] for d in diag_map.values())),
            "max_mc_se_wp_opt_bal": float(max(d["mc_se_wp_opt_bal"] for d in diag_map.values())),
            "max_split_rhat": float(max(rhats_valid)) if rhats_valid else None,
            "per_conversation": diag_map,
        }
        first_d = next(iter(diag_map.values()))
        if "state_space_invariant_note" in first_d:
            out["state_space_invariant_note"] = first_d["state_space_invariant_note"]
            out["global_max_utt_wgt_deg_dev"] = float(max(d["max_utt_wgt_deg_dev"] for d in diag_map.values()))
            out["global_max_ent_wgt_deg_dev"] = float(max(d["max_ent_wgt_deg_dev"] for d in diag_map.values()))
        return out

    def _compute_ok_sensitivity_subset(
        ok_convs: list[str],
        method_keys: tuple[str, ...],
    ) -> dict[str, Any]:
        ok_set = set(ok_convs)
        sub_out: dict[str, Any] = {
            "ok_conversations": ok_convs,
            "g_ok": len(ok_convs),
            "suites": {},
        }
        if len(ok_convs) == 0:
            return sub_out
        for suite_name, s_data in suites_output.items():
            sub_out["suites"][suite_name] = {}
            for stage_name, st_data in s_data["stages"].items():
                sub_out["suites"][suite_name][stage_name] = {}
                for m_key in method_keys:
                    pc_all = st_data["methods"][m_key]["per_cluster"]
                    pc_ok = [x for x in pc_all if x["cluster_id"] in ok_set]
                    if not pc_ok:
                        continue
                    ns = np.array([float(x["n_obs"]) for x in pc_ok], dtype=np.float64)
                    ybars = np.array([float(x["mean"]) for x in pc_ok], dtype=np.float64)
                    n_tot = float(np.sum(ns))
                    w = ns / n_tot
                    theta_pool = float(np.sum(w * ybars))
                    theta_unw = float(np.mean(ybars))
                    med = float(np.median(ybars))
                    g_ok = len(pc_ok)
                    devs = ybars - 0.5
                    d_w = w * devs
                    t_obs = float(np.sum(d_w))
                    if g_ok >= 1:
                        n_perm = 1 << g_ok
                        bits = (
                            np.arange(n_perm, dtype=np.uint32)[:, None]
                            >> np.arange(g_ok, dtype=np.uint32)
                        ) & 1
                        signs = np.where(bits == 1, 1.0, -1.0)
                        p_flip = float(np.mean(np.abs(signs @ d_w) >= abs(t_obs) - 1e-12))
                    else:
                        p_flip = float("nan")
                    sub_out["suites"][suite_name][stage_name][m_key] = {
                        "g_ok": g_ok,
                        "n_pairs_ok": int(n_tot),
                        "pooled_mean": theta_pool,
                        "unweighted_conv_mean": theta_unw,
                        "median_conv": med,
                        "p_flip_two_sided_pooled": p_flip,
                        "per_cluster": pc_ok,
                    }
        return sub_out

    agg_unw = _agg_null(null_unw_diags, "Bipartite-Unweighted-Rewired")
    agg_wgt = _agg_null(null_wgt_diags, "Bipartite-Weighted-Rewired")

    return {
        "primary_null_estimand": "expected_per_draw_win_rate: E_{G'~Null}[WR(A(G'))] = (1/R) sum_{r=1}^R WR(A^{(r)})",
        "null_models_independent_diagnostics": {
            "bipartite_unweighted_rewired": agg_unw,
            "bipartite_weighted_rewired": agg_wgt,
        },
        "null_models_ok_only_sensitivity": {
            "bipartite_unweighted_rewired": _compute_ok_sensitivity_subset(
                agg_unw["ok_conversations"],
                ("graph_rewired_unweighted", "hybrid_rewired_unweighted"),
            ),
            "bipartite_weighted_rewired": _compute_ok_sensitivity_subset(
                agg_wgt["ok_conversations"],
                ("graph_rewired_weighted", "hybrid_rewired_weighted"),
            ),
        },
        "suites": suites_output,
    }
