"""Follow-up Mechanistic Diagnostics D1, D2, D3 for Experiment 4 (strictly exploratory).

Runs strictly offline using frozen cached NER + MiniLM embeddings (zero edits to
primary results or manuscript):
  - D1: Mechanistic proof of the RecvNorm-tau utterance-retrieval counterexample
        (evidence vs non-evidence utterance degree d_u & Top-1 false-positive degree profile).
  - D2: S2 (Lexical-Match) vs S1 (Dense-Soft) vs S3 complementarity analysis
        (seed support size, Shannon entropy, Spearman(s_sem, s_PPR), and G=10 cluster diffs).
  - D3: Module C Full-Pool entity-intrusion decomposition by entity degree bucket
        (leaf d_e=1 vs mid 2<=d_e<=9 vs hub d_e>=10) across Graph-P, RecvNorm-P, RecvNorm-tau.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

_WORKSPACE = Path(__file__).resolve().parent.parent
if str(_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE))

from exp4_hetero_agent_audit.bipartite_graph import build_bipartite_graph
from exp4_hetero_agent_audit.config import (
    CACHE_DIR,
    DIFFUSION_L,
    DIFFUSION_LAMBDA,
    RECVNORM_TAU_MULT_PRIMARY,
    RESULTS_DIR,
    SEED_RANKING,
    install_offline_network_guard,
)
from exp4_hetero_agent_audit.data_loader import load_locomo10_verified
from exp4_hetero_agent_audit.embeddings import encode_and_cache_unique_texts
from exp4_hetero_agent_audit.entity_extractor import extract_entities_for_signals
from exp4_hetero_agent_audit.module_a_retrieval import (
    compute_ranking_metrics,
    score_conversation_queries_module_a,
)
from exp4_hetero_agent_audit.operators import (
    rank_candidates_randomized,
    score_recv_norm_tau,
)
from exp4_hetero_agent_audit.stats_cluster import summarize_cluster_inference


def _shannon_entropy(p: np.ndarray) -> float:
    pos = p[p > 0.0]
    if len(pos) == 0:
        return 0.0
    return float(-np.sum(pos * np.log2(pos)))


def run_followup_diagnostics() -> dict[str, Any]:
    install_offline_network_guard()
    bundle = load_locomo10_verified()
    ner_primary, _ = extract_entities_for_signals(
        bundle.signals, mode="primary", cache_path=CACHE_DIR / "ner_primary.json"
    )
    ner_textonly, _ = extract_entities_for_signals(
        bundle.signals, mode="text_only", cache_path=CACHE_DIR / "ner_text_only.json"
    )

    graphs = {}
    unique_texts: set[str] = set()
    for sig in bundle.signals:
        sid = sig.sample_id
        g = build_bipartite_graph(sid, ner_primary["conversations"][sid]["utterance_mentions"], weight_mode="tf")
        graphs[sid] = g
        g_to = build_bipartite_graph(sid, ner_textonly["conversations"][sid]["utterance_mentions"], weight_mode="tf")
        for u in sig.utterances:
            unique_texts.add(u.text_for_mode("primary"))
            unique_texts.add(u.text_for_mode("text_only"))
        for q in sig.questions:
            unique_texts.add(q.question_text)
        unique_texts.update(g.entities)
        unique_texts.update(g_to.entities)
        for qm in ner_primary["conversations"][sid]["question_mentions"].values():
            unique_texts.update(qm)
        for qm in ner_textonly["conversations"][sid]["question_mentions"].values():
            unique_texts.update(qm)

    emb_lookup, _, _ = encode_and_cache_unique_texts(
        sorted(unique_texts), CACHE_DIR / "minilm_exp4_embeddings.npz"
    )
    q_ments = {
        sig.sample_id: ner_primary["conversations"][sig.sample_id]["question_mentions"]
        for sig in bundle.signals
    }

    scored_s1 = {
        sig.sample_id: score_conversation_queries_module_a(
            sig, graphs[sig.sample_id], q_ments[sig.sample_id], emb_lookup,
            utterance_mode="primary", seed_strategy="S1",
        )
        for sig in bundle.signals
    }
    scored_s2 = {
        sig.sample_id: score_conversation_queries_module_a(
            sig, graphs[sig.sample_id], q_ments[sig.sample_id], emb_lookup,
            utterance_mode="primary", seed_strategy="S2",
        )
        for sig in bundle.signals
    }
    scored_s3 = {
        sig.sample_id: score_conversation_queries_module_a(
            sig, graphs[sig.sample_id], q_ments[sig.sample_id], emb_lookup,
            utterance_mode="primary", seed_strategy="S3",
        )
        for sig in bundle.signals
    }

    rng = np.random.default_rng(SEED_RANKING + 9090)

    # =========================================================================
    # D1: Evidence vs Non-Evidence utterance degree d_u & Top-1 FP degree profile
    # =========================================================================
    d1_convs_ev_diff: list[str] = []
    d1_ev_minus_nonev_du: list[float] = []
    d1_ev_du_all: list[float] = []
    d1_nonev_du_all: list[float] = []
    d1_ev_wc_all: list[float] = []
    d1_nonev_wc_all: list[float] = []
    d1_per_conv: list[dict[str, Any]] = []

    top1_ops = ("graph_p", "query_seeded_ppr", "recv_norm_p", "recv_norm_tau_utt", "dense_contextual")
    top1_du_all: dict[str, list[float]] = {m: [] for m in top1_ops}
    top1_fp_du_all: dict[str, list[float]] = {m: [] for m in top1_ops}

    # =========================================================================
    # D2: S1 vs S2 vs S3 seed entropy, support size, Spearman(s_sem, s_PPR), G=10 diffs
    # =========================================================================
    d2_convs: list[str] = []
    d2_metrics: dict[str, dict[str, list[float]]] = {
        s_tag: {"support": [], "entropy": [], "spearman_sem_ppr": [], "ppr_mrr": [], "hyb_mrr": [], "hyb_r5": [], "dense_mrr": [], "dense_r5": []}
        for s_tag in ("S1", "S2", "S3")
    }

    # =========================================================================
    # D3: Module C Full-Pool entity-intrusion breakdown by entity degree bucket
    # =========================================================================
    ops_c = ("graph_p", "recv_norm_p", "recv_norm_tau_global", "recv_norm_tau_utt", "recv_norm_tau_type_stratified")
    buckets = ("utterance", "ent_leaf_d1", "ent_mid_d2_9", "ent_hub_d10p")
    d3_top5: dict[str, dict[str, list[float]]] = {op: {b: [] for b in buckets} for op in ops_c}
    d3_top10: dict[str, dict[str, list[float]]] = {op: {b: [] for b in buckets} for op in ops_c}
    d3_convs: list[str] = []

    for sig, conv_lbl in zip(bundle.signals, bundle.labels):
        sid = sig.sample_id
        g = graphs[sid]
        n_utt = g.n_utt
        n_tot = g.n_total
        d_utt = g.deg_w[:n_utt]
        d_all = g.deg_w
        wc_utt = np.array([u.word_count_raw for u in sig.utterances], dtype=np.float64)
        utt_pool = np.arange(n_utt, dtype=np.int64)
        full_pool = np.arange(n_tot, dtype=np.int64)

        # Unique turns ever labeled as evidence in Cat 1-4
        ever_ev_turns = sorted({ti for q in conv_lbl.qa_answerable for ti in q.evidence_turn_indices})
        ever_ev_mask = np.zeros(n_utt, dtype=bool)
        ever_ev_mask[ever_ev_turns] = True
        ev_du_c = d_utt[ever_ev_mask]
        nonev_du_c = d_utt[~ever_ev_mask]
        d1_ev_du_all.extend(ev_du_c.tolist())
        d1_nonev_du_all.extend(nonev_du_c.tolist())
        d1_ev_wc_all.extend(wc_utt[ever_ev_mask].tolist())
        d1_nonev_wc_all.extend(wc_utt[~ever_ev_mask].tolist())

        d1_per_conv.append({
            "sample_id": sid,
            "n_ev_turns": int(ever_ev_mask.sum()),
            "n_nonev_turns": int((~ever_ev_mask).sum()),
            "mean_du_ev": float(np.mean(ev_du_c)),
            "median_du_ev": float(np.median(ev_du_c)),
            "mean_du_nonev": float(np.mean(nonev_du_c)),
            "median_du_nonev": float(np.median(nonev_du_c)),
            "ratio_mean_du": float(np.mean(ev_du_c) / max(1e-9, np.mean(nonev_du_c))),
            "frac_du_le2_ev": float(np.mean(ev_du_c <= 2.0)),
            "frac_du_le2_nonev": float(np.mean(nonev_du_c <= 2.0)),
        })

        for lbl in conv_lbl.qa_answerable:
            ev_set = set(lbl.evidence_turn_indices)
            mean_ev_q = float(np.mean([d_utt[i] for i in lbl.evidence_turn_indices]))
            mean_nonev_q = float(np.mean([d_utt[i] for i in range(n_utt) if i not in ev_set]))
            d1_convs_ev_diff.append(sid)
            d1_ev_minus_nonev_du.append(mean_ev_q - mean_nonev_q)

            sc1 = scored_s1[sid][lbl.qa_uid]
            for op in top1_ops:
                rk = rank_candidates_randomized(sc1["scores_utt"][op], utt_pool, rng)
                top1_idx = int(rk[0])
                top1_du_all[op].append(float(d_utt[top1_idx]))
                if top1_idx not in ev_set:
                    top1_fp_du_all[op].append(float(d_utt[top1_idx]))

            # D2 across S1, S2, S3
            d2_convs.append(sid)
            for s_tag, sc_map in (("S1", scored_s1), ("S2", scored_s2), ("S3", scored_s3)):
                entry = sc_map[sid][lbl.qa_uid]
                o_q = entry["o_q"]
                s_sem = entry["scores_utt"]["dense_contextual"]
                s_ppr = entry["scores_utt"]["query_seeded_ppr"]
                s_hyb = entry["scores_utt"]["hybrid_ppr"]

                d2_metrics[s_tag]["support"].append(float(np.count_nonzero(o_q > 0.0)))
                d2_metrics[s_tag]["entropy"].append(_shannon_entropy(o_q))
                if float(np.std(s_ppr)) > 1e-12 and float(np.std(s_sem)) > 1e-12:
                    rho_v = float(spearmanr(s_sem, s_ppr).statistic)
                else:
                    rho_v = 0.0
                d2_metrics[s_tag]["spearman_sem_ppr"].append(rho_v if np.isfinite(rho_v) else 0.0)

                rk_d = rank_candidates_randomized(s_sem, utt_pool, rng)
                rk_p = rank_candidates_randomized(s_ppr, utt_pool, rng)
                rk_h = rank_candidates_randomized(s_hyb, utt_pool, rng)
                m_d = compute_ranking_metrics(rk_d, lbl.evidence_turn_indices)
                m_p = compute_ranking_metrics(rk_p, lbl.evidence_turn_indices)
                m_h = compute_ranking_metrics(rk_h, lbl.evidence_turn_indices)
                d2_metrics[s_tag]["dense_mrr"].append(m_d["mrr"])
                d2_metrics[s_tag]["dense_r5"].append(m_d["recall_at_5"])
                d2_metrics[s_tag]["ppr_mrr"].append(m_p["mrr"])
                d2_metrics[s_tag]["hyb_mrr"].append(m_h["mrr"])
                d2_metrics[s_tag]["hyb_r5"].append(m_h["recall_at_5"])

            # D3: Module C entity intrusion by degree bucket
            d3_convs.append(sid)
            a_full = sc1["scores_full"]["graph_p"]
            s_tstrat = score_recv_norm_tau(
                g, sc1["o_q"], L=DIFFUSION_L, lam=DIFFUSION_LAMBDA,
                tau_mult=RECVNORM_TAU_MULT_PRIMARY, tau_scope="type_stratified", a_precomputed=a_full,
            )
            full_vecs = {
                "graph_p": a_full,
                "recv_norm_p": sc1["scores_full"]["recv_norm_p"],
                "recv_norm_tau_global": sc1["scores_full"]["recv_norm_tau_global"],
                "recv_norm_tau_utt": sc1["scores_full"]["recv_norm_tau_utt"],
                "recv_norm_tau_type_stratified": s_tstrat,
            }
            for op in ops_c:
                rk_f = rank_candidates_randomized(full_vecs[op], full_pool, rng)
                for k_cut, store in ((5, d3_top5), (10, d3_top10)):
                    top_k = rk_f[:k_cut]
                    cnts = {b: 0 for b in buckets}
                    for node_i in top_k:
                        ni = int(node_i)
                        if ni < n_utt:
                            cnts["utterance"] += 1
                        else:
                            de = float(d_all[ni])
                            if de <= 1.0 + 1e-9:
                                cnts["ent_leaf_d1"] += 1
                            elif de < 10.0 - 1e-9:
                                cnts["ent_mid_d2_9"] += 1
                            else:
                                cnts["ent_hub_d10p"] += 1
                    for b in buckets:
                        store[op][b].append(cnts[b] / float(k_cut))

    # Summarize D1
    d1_summary = {
        "overall_ev_turn_du_mean": float(np.mean(d1_ev_du_all)),
        "overall_ev_turn_du_median": float(np.median(d1_ev_du_all)),
        "overall_nonev_turn_du_mean": float(np.mean(d1_nonev_du_all)),
        "overall_nonev_turn_du_median": float(np.median(d1_nonev_du_all)),
        "overall_ev_word_count_mean": float(np.mean(d1_ev_wc_all)),
        "overall_nonev_word_count_mean": float(np.mean(d1_nonev_wc_all)),
        "overall_ev_du_le2_frac": float(np.mean(np.asarray(d1_ev_du_all) <= 2.0)),
        "overall_nonev_du_le2_frac": float(np.mean(np.asarray(d1_nonev_du_all) <= 2.0)),
        "qa_ev_minus_nonev_du_cluster_stats": summarize_cluster_inference(
            d1_convs_ev_diff, d1_ev_minus_nonev_du, null_value=0.0, estimand_name="D1:du_ev_minus_nonev"
        ),
        "per_conversation": d1_per_conv,
        "top1_prediction_degree_profile": {
            op: {
                "all_top1_du_mean": float(np.mean(top1_du_all[op])),
                "all_top1_du_median": float(np.median(top1_du_all[op])),
                "all_top1_frac_du_le2": float(np.mean(np.asarray(top1_du_all[op]) <= 2.0)),
                "fp_top1_n": len(top1_fp_du_all[op]),
                "fp_top1_du_mean": float(np.mean(top1_fp_du_all[op])),
                "fp_top1_du_median": float(np.median(top1_fp_du_all[op])),
                "fp_top1_frac_du_le2": float(np.mean(np.asarray(top1_fp_du_all[op]) <= 2.0)),
            }
            for op in top1_ops
        },
    }

    # Summarize D2
    d2_profiles = {}
    for s_tag in ("S1", "S2", "S3"):
        d2_profiles[s_tag] = {
            "mean_seed_support_size": float(np.mean(d2_metrics[s_tag]["support"])),
            "median_seed_support_size": float(np.median(d2_metrics[s_tag]["support"])),
            "mean_seed_entropy_bits": float(np.mean(d2_metrics[s_tag]["entropy"])),
            "mean_spearman_sem_vs_ppr": float(np.mean(d2_metrics[s_tag]["spearman_sem_ppr"])),
            "ppr_mrr": float(np.mean(d2_metrics[s_tag]["ppr_mrr"])),
            "hybrid_ppr_mrr": float(np.mean(d2_metrics[s_tag]["hyb_mrr"])),
            "hybrid_ppr_r5": float(np.mean(d2_metrics[s_tag]["hyb_r5"])),
        }

    d2_contrasts = {
        "role_warning": "STRICTLY EXPLORATORY POST-HOC DIAGNOSTIC (does not replace pre-locked S1 confirmatory analysis).",
        "hyb_ppr_s2_minus_dense_mrr": summarize_cluster_inference(
            d2_convs,
            (np.asarray(d2_metrics["S2"]["hyb_mrr"]) - np.asarray(d2_metrics["S2"]["dense_mrr"])).tolist(),
            null_value=0.0,
            estimand_name="D2:HybPPR_S2_minus_Dense:mrr",
        ),
        "hyb_ppr_s2_minus_dense_r5": summarize_cluster_inference(
            d2_convs,
            (np.asarray(d2_metrics["S2"]["hyb_r5"]) - np.asarray(d2_metrics["S2"]["dense_r5"])).tolist(),
            null_value=0.0,
            estimand_name="D2:HybPPR_S2_minus_Dense:r5",
        ),
        "hyb_ppr_s2_minus_s1_mrr": summarize_cluster_inference(
            d2_convs,
            (np.asarray(d2_metrics["S2"]["hyb_mrr"]) - np.asarray(d2_metrics["S1"]["hyb_mrr"])).tolist(),
            null_value=0.0,
            estimand_name="D2:HybPPR_S2_minus_S1:mrr",
        ),
        "hyb_ppr_s1_minus_dense_mrr": summarize_cluster_inference(
            d2_convs,
            (np.asarray(d2_metrics["S1"]["hyb_mrr"]) - np.asarray(d2_metrics["S1"]["dense_mrr"])).tolist(),
            null_value=0.0,
            estimand_name="D2:HybPPR_S1_minus_Dense:mrr",
        ),
        "ppr_s2_minus_s1_mrr": summarize_cluster_inference(
            d2_convs,
            (np.asarray(d2_metrics["S2"]["ppr_mrr"]) - np.asarray(d2_metrics["S1"]["ppr_mrr"])).tolist(),
            null_value=0.0,
            estimand_name="D2:PPR_S2_minus_S1:mrr",
        ),
    }

    # Summarize D3
    d3_summary = {
        "top5": {
            op: {b: float(np.mean(d3_top5[op][b])) for b in buckets}
            for op in ops_c
        },
        "top10": {
            op: {b: float(np.mean(d3_top10[op][b])) for b in buckets}
            for op in ops_c
        },
        "top10_cluster_stats_leaf_vs_hub": {
            op: {
                "leaf_d1": summarize_cluster_inference(d3_convs, d3_top10[op]["ent_leaf_d1"], null_value=0.0),
                "mid_d2_9": summarize_cluster_inference(d3_convs, d3_top10[op]["ent_mid_d2_9"], null_value=0.0),
                "hub_d10p": summarize_cluster_inference(d3_convs, d3_top10[op]["ent_hub_d10p"], null_value=0.0),
            }
            for op in ("graph_p", "recv_norm_p", "recv_norm_tau_global")
        },
    }

    out = {
        "D1_recvnorm_counterexample_mechanism": d1_summary,
        "D2_seed_complementarity_s1_s2_s3": {"profiles": d2_profiles, "exploratory_contrasts": d2_contrasts},
        "D3_module_c_entity_intrusion_degree_buckets": d3_summary,
    }
    out_path = RESULTS_DIR / "exp4_followup_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[D1-D3] Saved to {out_path}")

    # Concise console printout for immediate inspection
    print("\n=== D1: Evidence vs Non-Evidence d_u ===")
    print(f"  Evidence turns: mean d_u={d1_summary['overall_ev_turn_du_mean']:.2f} (med={d1_summary['overall_ev_turn_du_median']:.1f}, wc={d1_summary['overall_ev_word_count_mean']:.1f}, d_u<=2: {100*d1_summary['overall_ev_du_le2_frac']:.1f}%)")
    print(f"  Non-ev turns:   mean d_u={d1_summary['overall_nonev_turn_du_mean']:.2f} (med={d1_summary['overall_nonev_turn_du_median']:.1f}, wc={d1_summary['overall_nonev_word_count_mean']:.1f}, d_u<=2: {100*d1_summary['overall_nonev_du_le2_frac']:.1f}%)")
    cs = d1_summary["qa_ev_minus_nonev_du_cluster_stats"]
    print(f"  QA-level d_u(ev) - d_u(non-ev): {cs['pooled_dev']:+.3f} (p_flip={cs['sign_flip_primary']['p_two_sided_pooled']:.4f}, {cs['directions']['summary']})")
    print("  Top-1 False-Positive d_u profile:")
    for op, prof in d1_summary["top1_prediction_degree_profile"].items():
        print(f"    {op:20s}: FP mean d_u={prof['fp_top1_du_mean']:.2f}, med={prof['fp_top1_du_median']:.1f}, frac(d_u<=2)={100*prof['fp_top1_frac_du_le2']:.1f}%")

    print("\n=== D2: Seed Complementarity (S1 vs S2 vs S3) ===")
    for s_tag, p in d2_profiles.items():
        print(f"  {s_tag}: support={p['mean_seed_support_size']:.2f}, H={p['mean_seed_entropy_bits']:.2f} bits, Spearman(sem,PPR)={p['mean_spearman_sem_vs_ppr']:.3f}, PPR_MRR={p['ppr_mrr']:.4f}, Hyb_MRR={p['hybrid_ppr_mrr']:.4f}, Hyb_R5={p['hybrid_ppr_r5']:.4f}")
    for ck in ("hyb_ppr_s2_minus_dense_mrr", "hyb_ppr_s2_minus_dense_r5", "hyb_ppr_s2_minus_s1_mrr", "hyb_ppr_s1_minus_dense_mrr"):
        c = d2_contrasts[ck]
        print(f"  {ck:28s}: delta={c['pooled_dev']:+.4f}, p_flip={c['sign_flip_primary']['p_two_sided_pooled']:.4f}, wildW={c['wild_cluster_bootstrap_auxiliary']['webb6']['p_wild']:.4f}, {c['directions']['n_positive']}/10+")

    print("\n=== D3: Module C Top-5 & Top-10 Entity Intrusion by Degree Bucket ===")
    for cut_lbl, tbl in (("Top-5", d3_summary["top5"]), ("Top-10", d3_summary["top10"])):
        print(f"  [{cut_lbl}]")
        for op in ops_c:
            r = tbl[op]
            print(f"    {op:30s}: Utt={100*r['utterance']:5.1f}% | Leaf(d=1)={100*r['ent_leaf_d1']:5.1f}% | Mid(2-9)={100*r['ent_mid_d2_9']:5.1f}% | Hub(>=10)={100*r['ent_hub_d10p']:5.1f}%")
    return out


if __name__ == "__main__":
    run_followup_diagnostics()
