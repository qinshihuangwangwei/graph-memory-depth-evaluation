"""Module C: Hub x Pool Interaction (Full Pool V_utt U V_ent vs Filtered Pool V_utt).

Evaluates the 2x2 interaction crossing:
  - Candidate Pool: Full Pool (V_utt U V_ent) vs Filtered Pool (V_utt only)
  - Receiver Normalization: Graph-P vs RecvNorm-P vs RecvNorm-tau (global shared tau)

Mathematical scale-comparability discipline:
  - PRIMARY RecvNorm-tau in Module C uses GLOBAL shared tau_global = median{d_v > 0 : v in V}
    so the denominator (d_v + tau_global) is 100% IDENTICAL across Full Pool and Filtered Pool,
    isolating Pool x Normalization cleanly without shifting tau between pools.
  - Secondary diagnostics ALSO report RecvNorm-tau (utt) and RecvNorm-tau (type_stratified)
    alongside exact per-conversation (tau_global, tau_utt, tau_ent) and entity-intrusion rates
    in Top-5 / Top-10 of Full Pool.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from exp4_hetero_agent_audit.bipartite_graph import BipartiteMemoryGraph
from exp4_hetero_agent_audit.config import (
    DIFFUSION_L,
    DIFFUSION_LAMBDA,
    RECVNORM_TAU_MULT_PRIMARY,
    SEED_RANKING,
)
from exp4_hetero_agent_audit.data_loader import ConversationLabels
from exp4_hetero_agent_audit.module_a_retrieval import compute_ranking_metrics
from exp4_hetero_agent_audit.operators import (
    compute_tau_value,
    rank_candidates_randomized,
    score_recv_norm_tau,
)
from exp4_hetero_agent_audit.stats_cluster import (
    holm_bonferroni,
    summarize_cluster_inference,
)


def run_module_c_hub_pool(
    labels_all: tuple[ConversationLabels, ...],
    graphs_by_conv: dict[str, BipartiteMemoryGraph],
    scored_by_conv: dict[str, dict[str, dict[str, Any]]],
    *,
    seed: int = SEED_RANKING,
) -> dict[str, Any]:
    """Execute Module C across all G=10 conversations on Cat 1-4 valid QAs."""
    rng = np.random.default_rng(seed + 3030)

    tau_scale_table: list[dict[str, Any]] = []
    convs: list[str] = []

    ops_c = (
        "graph_p",
        "recv_norm_p",
        "recv_norm_tau_global",
        "recv_norm_tau_utt",
        "recv_norm_tau_type_stratified",
    )

    cell_metrics: dict[str, dict[str, dict[str, list[float]]]] = {
        pool_name: {
            op: {"mrr": [], "recall_at_5": [], "recall_at_10": [], "ent_intrusion_top5": [], "ent_intrusion_top10": []}
            for op in ops_c
        }
        for pool_name in ("full_pool", "filtered_pool")
    }

    for conv_lbl in labels_all:
        sid = conv_lbl.sample_id
        graph = graphs_by_conv[sid]
        n_utt = graph.n_utt
        n_tot = graph.n_total
        full_pool = np.arange(n_tot, dtype=np.int64)
        filt_pool = np.arange(n_utt, dtype=np.int64)

        _, tau_g_info = compute_tau_value(graph, tau_mult=RECVNORM_TAU_MULT_PRIMARY, tau_scope="global")
        _, tau_u_info = compute_tau_value(graph, tau_mult=RECVNORM_TAU_MULT_PRIMARY, tau_scope="utt")
        _, tau_t_info = compute_tau_value(graph, tau_mult=RECVNORM_TAU_MULT_PRIMARY, tau_scope="type_stratified")
        tau_scale_table.append({
            "sample_id": sid,
            "n_utt": n_utt,
            "n_ent": graph.n_ent,
            "tau_global": tau_g_info["tau_used"],
            "tau_utt": tau_u_info["tau_used"],
            "tau_ent": tau_t_info["tau_used_ent"],
            "ratio_tau_utt_over_global": float(tau_u_info["tau_used"] / max(1e-12, tau_g_info["tau_used"])),
        })

        conv_sc = scored_by_conv[sid]
        for lbl in conv_lbl.qa_answerable:
            convs.append(sid)
            sc_entry = conv_sc[lbl.qa_uid]
            a_full = sc_entry["scores_full"]["graph_p"]
            s_type_strat = score_recv_norm_tau(
                graph,
                sc_entry["o_q"],
                L=DIFFUSION_L,
                lam=DIFFUSION_LAMBDA,
                tau_mult=RECVNORM_TAU_MULT_PRIMARY,
                tau_scope="type_stratified",
                a_precomputed=a_full,
            )
            full_map = {
                "graph_p": a_full,
                "recv_norm_p": sc_entry["scores_full"]["recv_norm_p"],
                "recv_norm_tau_global": sc_entry["scores_full"]["recv_norm_tau_global"],
                "recv_norm_tau_utt": sc_entry["scores_full"]["recv_norm_tau_utt"],
                "recv_norm_tau_type_stratified": s_type_strat,
            }

            for op in ops_c:
                sc_vec = full_map[op]
                # Full Pool (V_utt U V_ent)
                rk_full = rank_candidates_randomized(sc_vec, full_pool, rng)
                met_full = compute_ranking_metrics(rk_full, lbl.evidence_turn_indices)
                intr5 = float(np.mean(rk_full[:5] >= n_utt)) if len(rk_full) >= 5 else 0.0
                intr10 = float(np.mean(rk_full[:10] >= n_utt)) if len(rk_full) >= 10 else 0.0
                cell_metrics["full_pool"][op]["mrr"].append(met_full["mrr"])
                cell_metrics["full_pool"][op]["recall_at_5"].append(met_full["recall_at_5"])
                cell_metrics["full_pool"][op]["recall_at_10"].append(met_full["recall_at_10"])
                cell_metrics["full_pool"][op]["ent_intrusion_top5"].append(intr5)
                cell_metrics["full_pool"][op]["ent_intrusion_top10"].append(intr10)

                # Filtered Pool (V_utt only)
                rk_filt = rank_candidates_randomized(sc_vec, filt_pool, rng)
                met_filt = compute_ranking_metrics(rk_filt, lbl.evidence_turn_indices)
                cell_metrics["filtered_pool"][op]["mrr"].append(met_filt["mrr"])
                cell_metrics["filtered_pool"][op]["recall_at_5"].append(met_filt["recall_at_5"])
                cell_metrics["filtered_pool"][op]["recall_at_10"].append(met_filt["recall_at_10"])
                cell_metrics["filtered_pool"][op]["ent_intrusion_top5"].append(0.0)
                cell_metrics["filtered_pool"][op]["ent_intrusion_top10"].append(0.0)

    # Summarize all 2 x 5 cells
    cells_summary: dict[str, Any] = {}
    for pool_name in ("full_pool", "filtered_pool"):
        cells_summary[pool_name] = {}
        for op in ops_c:
            cells_summary[pool_name][op] = {
                mk: summarize_cluster_inference(
                    convs, cell_metrics[pool_name][op][mk], null_value=0.0, estimand_name=f"ModC:{pool_name}:{op}:{mk}"
                )
                for mk in ("mrr", "recall_at_5", "recall_at_10", "ent_intrusion_top5", "ent_intrusion_top10")
            }

    # CONFIRMATORY C3: 2x2 Difference-in-Differences Interaction I_g (m=2 Holm within metric)
    # I_g = (M_{Filtered, Norm} - M_{Filtered, GraphP}) - (M_{Full, Norm} - M_{Full, GraphP})
    confirmatory_c3: dict[str, Any] = {}
    simple_effects: dict[str, Any] = {}

    for mk in ("mrr", "recall_at_5"):
        gp_full = np.asarray(cell_metrics["full_pool"]["graph_p"][mk])
        gp_filt = np.asarray(cell_metrics["filtered_pool"]["graph_p"][mk])
        rp_full = np.asarray(cell_metrics["full_pool"]["recv_norm_p"][mk])
        rp_filt = np.asarray(cell_metrics["filtered_pool"]["recv_norm_p"][mk])
        rt_full = np.asarray(cell_metrics["full_pool"]["recv_norm_tau_global"][mk])
        rt_filt = np.asarray(cell_metrics["filtered_pool"]["recv_norm_tau_global"][mk])

        did_rp = (rp_filt - gp_filt) - (rp_full - gp_full)
        did_rt = (rt_filt - gp_filt) - (rt_full - gp_full)

        res_rp = summarize_cluster_inference(
            convs, did_rp.tolist(), null_value=0.0, estimand_name=f"C3a:DiD_RecvNormP:{mk}"
        )
        res_rt = summarize_cluster_inference(
            convs, did_rt.tolist(), null_value=0.0, estimand_name=f"C3b:DiD_RecvNormTauGlobal:{mk}"
        )
        p_h = holm_bonferroni([
            res_rp["sign_flip_primary"]["p_two_sided_pooled"],
            res_rt["sign_flip_primary"]["p_two_sided_pooled"],
        ])
        res_rp["holm_adjusted_p_flip"] = p_h[0]
        res_rt["holm_adjusted_p_flip"] = p_h[1]

        confirmatory_c3[mk] = {
            "family_size_m": 2,
            "C3a_did_recv_norm_p_vs_graph_p": res_rp,
            "C3b_did_recv_norm_tau_global_vs_graph_p": res_rt,
        }
        simple_effects[mk] = {
            "full_pool_recv_norm_p_minus_graph_p": summarize_cluster_inference(
                convs, (rp_full - gp_full).tolist(), null_value=0.0, estimand_name=f"ModC:Full:RP-GP:{mk}"
            ),
            "filtered_pool_recv_norm_p_minus_graph_p": summarize_cluster_inference(
                convs, (rp_filt - gp_filt).tolist(), null_value=0.0, estimand_name=f"ModC:Filt:RP-GP:{mk}"
            ),
            "full_pool_recv_norm_tau_global_minus_graph_p": summarize_cluster_inference(
                convs, (rt_full - gp_full).tolist(), null_value=0.0, estimand_name=f"ModC:Full:RTg-GP:{mk}"
            ),
            "filtered_pool_recv_norm_tau_global_minus_graph_p": summarize_cluster_inference(
                convs, (rt_filt - gp_filt).tolist(), null_value=0.0, estimand_name=f"ModC:Filt:RTg-GP:{mk}"
            ),
        }

    return {
        "n_qa": len(convs),
        "tau_scale_comparability_per_conv": tau_scale_table,
        "cells": cells_summary,
        "confirmatory_c3_did": confirmatory_c3,
        "simple_effects": simple_effects,
    }
