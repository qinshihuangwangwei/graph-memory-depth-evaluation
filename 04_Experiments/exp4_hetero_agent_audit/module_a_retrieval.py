"""Module A: Real Evidence Retrieval on LoCoMo-10 (Retrospective Retrieval Benchmark).

Evaluates:
  - Dense-Contextual (frozen all-MiniLM-L6-v2)
  - Query-Seeded PPR (alpha=0.85, frozen S1; explicitly attributed as containing
    frontend MiniLM entity-linking semantics)
  - Graph-P (L=3, lam=0.85, S1)
  - RecvNorm-P (D^+ a_q, S1)
  - RecvNorm-tau (utt) and RecvNorm-tau (global) (c=1.0, S1)
  - Hybrid-PPR (0.5 z_sem + 0.5 z_ppr)
  - Hybrid-RecvNorm-tau (0.5 z_sem + 0.5 z_recvnorm_tau_utt)

Includes:
  - Confirmatory G=10 paired contrasts (Holm-controlled m=2 on MRR and Recall@5)
  - Strictly post-hoc stratifications:
      (1) Image provenance (verified_image vs no_image vs unverified_caption_isolated)
      (2) QA Category (Cat 1-4; segregated Cat 5 adversarial distractor diagnostic)
      (3) Query-Entity / Query-Answer overlap (post-hoc diagnostic ONLY)
      (4) Post-evidence temporal leakage (Clean-Post vs Leaked-Post + Oracle-Cutoff Counterfactual)
  - Independent pre-locked ablations:
      text_only (no blip_caption), Seed S2 (lexical-match baseline without dense EL),
      Seed S3 (dual-side utterance+entity), binary edge weights, tau_mult sensitivity.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from exp4_hetero_agent_audit.bipartite_graph import BipartiteMemoryGraph
from exp4_hetero_agent_audit.config import (
    DIFFUSION_L,
    DIFFUSION_LAMBDA,
    PPR_ALPHA,
    RECVNORM_TAU_MULT_PRIMARY,
    RECVNORM_TAU_MULT_SENSITIVITY,
    SEED_RANKING,
)
from exp4_hetero_agent_audit.data_loader import (
    ConversationLabels,
    ConversationSignal,
    QALabelRecord,
)
from exp4_hetero_agent_audit.operators import (
    build_seed_s1_dense_entity,
    build_seed_s2_lexical_entity,
    build_seed_s3_dual_side,
    rank_candidates_randomized,
    score_graph_p,
    score_hybrid_pool,
    score_ppr,
    score_recv_norm_p,
    score_recv_norm_tau,
)
from exp4_hetero_agent_audit.stats_cluster import (
    benjamini_hochberg,
    holm_bonferroni,
    summarize_cluster_inference,
)

MODULE_A_METHODS = (
    "dense_contextual",
    "query_seeded_ppr",
    "graph_p",
    "recv_norm_p",
    "recv_norm_tau_utt",
    "recv_norm_tau_global",
    "hybrid_ppr",
    "hybrid_recv_norm_tau",
)


def compute_ranking_metrics(
    ranked_indices: np.ndarray,
    evidence_indices: tuple[int, ...],
) -> dict[str, float]:
    """Compute MRR, Recall@1/5/10, Hit@5, NDCG@10 on a full ranked utterance list."""
    ev_set = set(evidence_indices)
    n_ev = len(ev_set)
    if n_ev == 0 or len(ranked_indices) == 0:
        return {"mrr": 0.0, "recall_at_1": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0, "hit_at_5": 0.0, "ndcg_at_10": 0.0}

    first_rank: int | None = None
    dcg10 = 0.0
    hits_1 = 0
    hits_5 = 0
    hits_10 = 0

    for rank0, idx in enumerate(ranked_indices):
        if int(idx) in ev_set:
            rank1 = rank0 + 1
            if first_rank is None:
                first_rank = rank1
            if rank1 <= 1:
                hits_1 += 1
            if rank1 <= 5:
                hits_5 += 1
            if rank1 <= 10:
                hits_10 += 1
                dcg10 += 1.0 / np.log2(rank1 + 1.0)
            if rank1 > 10 and first_rank is not None:
                # Can break once past rank 10 if first_rank already found
                break

    idcg10 = sum(1.0 / np.log2(r + 1.0) for r in range(1, min(n_ev, 10) + 1))
    return {
        "mrr": (1.0 / first_rank) if first_rank is not None else 0.0,
        "recall_at_1": float(hits_1 / n_ev),
        "recall_at_5": float(hits_5 / n_ev),
        "recall_at_10": float(hits_10 / n_ev),
        "hit_at_5": 1.0 if hits_5 > 0 else 0.0,
        "ndcg_at_10": float(dcg10 / idcg10) if idcg10 > 0.0 else 0.0,
    }


def score_conversation_queries_module_a(
    signal: ConversationSignal,
    graph: BipartiteMemoryGraph,
    q_mentions_map: dict[str, list[str]],
    emb_lookup: dict[str, np.ndarray],
    *,
    utterance_mode: str = "primary",
    seed_strategy: str = "S1",
    tau_mult: float = RECVNORM_TAU_MULT_PRIMARY,
    seed: int = SEED_RANKING,
) -> dict[str, dict[str, Any]]:
    """Compute label-free scores for EVERY question in a conversation (Zero Label Access!).

    Returns dict keyed by `qa_uid` containing per-method score arrays on V_utt,
    seed vector `o_q`, seed metadata, and z-score degeneracy flags.
    """
    n_utt = graph.n_utt
    utt_pool = np.arange(n_utt, dtype=np.int64)
    utt_emb_mat = np.vstack([emb_lookup[u.text_for_mode(utterance_mode)] for u in signal.utterances])
    ent_emb_mat = (
        np.vstack([emb_lookup[e] for e in graph.entities])
        if graph.n_ent > 0
        else np.zeros((0, utt_emb_mat.shape[1]), dtype=np.float64)
    )

    rng = np.random.default_rng(seed + signal.conv_idx * 1009)
    out: dict[str, dict[str, Any]] = {}

    for q in signal.questions:
        v_q = emb_lookup[q.question_text]
        s_sem_utt = utt_emb_mat @ v_q  # shape (n_utt,)
        q_ments = q_mentions_map.get(q.qa_uid, [])

        if seed_strategy == "S1":
            o_q, seed_meta = build_seed_s1_dense_entity(
                graph, q_ments, q.question_text, emb_lookup, ent_emb_mat, rng=rng
            )
        elif seed_strategy == "S2":
            o_q, seed_meta = build_seed_s2_lexical_entity(graph, q_ments)
        elif seed_strategy == "S3":
            o_s1, _ = build_seed_s1_dense_entity(
                graph, q_ments, q.question_text, emb_lookup, ent_emb_mat, rng=rng
            )
            o_q, seed_meta = build_seed_s3_dual_side(graph, o_s1, s_sem_utt, rng=rng)
        else:
            raise ValueError(f"Unknown seed_strategy: {seed_strategy}")

        a_full = score_graph_p(graph, o_q, L=DIFFUSION_L, lam=DIFFUSION_LAMBDA)
        ppr_full = score_ppr(graph, o_q, alpha=PPR_ALPHA)
        recv_p_full = score_recv_norm_p(graph, o_q, L=DIFFUSION_L, lam=DIFFUSION_LAMBDA, a_precomputed=a_full)
        recv_tau_utt_full = score_recv_norm_tau(
            graph, o_q, L=DIFFUSION_L, lam=DIFFUSION_LAMBDA, tau_mult=tau_mult, tau_scope="utt", a_precomputed=a_full
        )
        recv_tau_glob_full = score_recv_norm_tau(
            graph, o_q, L=DIFFUSION_L, lam=DIFFUSION_LAMBDA, tau_mult=tau_mult, tau_scope="global", a_precomputed=a_full
        )

        s_ppr = ppr_full[:n_utt]
        s_gp = a_full[:n_utt]
        s_rp = recv_p_full[:n_utt]
        s_rt_utt = recv_tau_utt_full[:n_utt]
        s_rt_glob = recv_tau_glob_full[:n_utt]

        s_hyb_ppr, deg_ppr = score_hybrid_pool(s_sem_utt, s_ppr, utt_pool)
        s_hyb_rtau, deg_rtau = score_hybrid_pool(s_sem_utt, s_rt_utt, utt_pool)

        out[q.qa_uid] = {
            "o_q": o_q,
            "seed_meta": seed_meta,
            "degeneracy": {
                "hybrid_ppr_graph_degenerate": deg_ppr["graph_degenerate"],
                "hybrid_rtau_graph_degenerate": deg_rtau["graph_degenerate"],
                "sem_degenerate": deg_ppr["sem_degenerate"],
            },
            "scores_utt": {
                "dense_contextual": s_sem_utt,
                "query_seeded_ppr": s_ppr,
                "graph_p": s_gp,
                "recv_norm_p": s_rp,
                "recv_norm_tau_utt": s_rt_utt,
                "recv_norm_tau_global": s_rt_glob,
                "hybrid_ppr": s_hyb_ppr,
                "hybrid_recv_norm_tau": s_hyb_rtau,
            },
            "scores_full": {
                "graph_p": a_full,
                "recv_norm_p": recv_p_full,
                "recv_norm_tau_global": recv_tau_glob_full,
                "recv_norm_tau_utt": recv_tau_utt_full,
            },
        }
    return out


def evaluate_module_a_records(
    labels_all: tuple[ConversationLabels, ...],
    scored_by_conv: dict[str, dict[str, dict[str, Any]]],
    *,
    q_mentions_by_conv: dict[str, dict[str, list[str]]],
    answer_entities_posthoc: dict[str, list[str]] | None = None,
    seed: int = SEED_RANKING,
    include_cat5_segregated: bool = True,
    oracle_cutoff_diagnostic: bool = False,
) -> dict[str, Any]:
    """Evaluate Module A behind the hard Zero-Leakage Barrier."""
    rng = np.random.default_rng(seed + 777)

    # Per-QA metric records (Cat 1-4 answerable ONLY for primary!)
    qa_records: list[dict[str, Any]] = []
    degen_counts = {"hybrid_ppr_graph_degenerate": 0, "hybrid_rtau_graph_degenerate": 0, "empty_seeds": 0}

    for conv_lbl in labels_all:
        sid = conv_lbl.sample_id
        conv_scores = scored_by_conv[sid]
        n_utt = len(next(iter(conv_scores.values()))["scores_utt"]["dense_contextual"])
        utt_pool = np.arange(n_utt, dtype=np.int64)

        for lbl in conv_lbl.qa_answerable:
            sc_entry = conv_scores[lbl.qa_uid]
            if sc_entry["degeneracy"]["hybrid_ppr_graph_degenerate"]:
                degen_counts["hybrid_ppr_graph_degenerate"] += 1
            if sc_entry["degeneracy"]["hybrid_rtau_graph_degenerate"]:
                degen_counts["hybrid_rtau_graph_degenerate"] += 1
            if sc_entry["seed_meta"].get("n_seed_nodes", 0) == 0:
                degen_counts["empty_seeds"] += 1

            # Post-hoc Query-Entity overlap diagnostic (NEVER touches scoring)
            q_ents = set(q_mentions_by_conv[sid].get(lbl.qa_uid, []))
            ans_ents = set(answer_entities_posthoc.get(lbl.qa_uid, [])) if answer_entities_posthoc else set()
            has_q_ent_overlap = bool(len(q_ents & ans_ents) > 0) or lbl.query_contains_exact_answer

            metrics_by_method: dict[str, dict[str, float]] = {}
            oracle_metrics_by_method: dict[str, dict[str, float]] = {}

            for m_name in MODULE_A_METHODS:
                sc = sc_entry["scores_utt"][m_name]
                ranked = rank_candidates_randomized(sc, utt_pool, rng)
                metrics_by_method[m_name] = compute_ranking_metrics(ranked, lbl.evidence_turn_indices)

                if oracle_cutoff_diagnostic and lbl.last_ev_turn_idx is not None:
                    # Strictly diagnostic counterfactual: mask turns after last_ev_turn_idx
                    cut_pool = np.arange(lbl.last_ev_turn_idx + 1, dtype=np.int64)
                    ranked_cut = rank_candidates_randomized(sc, cut_pool, rng)
                    oracle_metrics_by_method[m_name] = compute_ranking_metrics(ranked_cut, lbl.evidence_turn_indices)

            qa_records.append({
                "qa_uid": lbl.qa_uid,
                "sample_id": sid,
                "category": lbl.category,
                "evidence_image_stratum": lbl.evidence_image_stratum,
                "has_q_ent_overlap": has_q_ent_overlap,
                "query_contains_exact_answer": lbl.query_contains_exact_answer,
                "query_shares_answer_tok50": lbl.query_shares_answer_tok50,
                "post_ev_exact_answer_leak": lbl.post_ev_exact_answer_leak,
                "post_ev_token50_answer_leak": lbl.post_ev_token50_answer_leak,
                "metrics": metrics_by_method,
                "oracle_cutoff_metrics": oracle_metrics_by_method,
            })

    def _summarize_subset(sub_recs: list[dict[str, Any]], label_tag: str, metric_key: str = "mrr") -> dict[str, Any]:
        convs = [r["sample_id"] for r in sub_recs]
        methods_out: dict[str, Any] = {}
        for m_name in MODULE_A_METHODS:
            vals = [r["metrics"][m_name][metric_key] for r in sub_recs]
            methods_out[m_name] = summarize_cluster_inference(
                convs, vals, null_value=0.0, estimand_name=f"{label_tag}:{m_name}:{metric_key}"
            )
        return {"n_qa": len(sub_recs), "metric": metric_key, "methods": methods_out}

    # Overall summaries across all 5 retrieval metrics
    overall_by_metric: dict[str, Any] = {}
    for mk in ("mrr", "recall_at_5", "recall_at_1", "recall_at_10", "ndcg_at_10"):
        overall_by_metric[mk] = _summarize_subset(qa_records, "overall", mk)

    # CONFIRMATORY FAMILY C1 (m = 2 paired contrasts on MRR and Recall@5, Holm-adjusted)
    convs_all = [r["sample_id"] for r in qa_records]
    confirmatory_c1: dict[str, Any] = {}
    for mk in ("mrr", "recall_at_5"):
        diff_pure = [
            r["metrics"]["recv_norm_tau_utt"][mk] - r["metrics"]["query_seeded_ppr"][mk]
            for r in qa_records
        ]
        diff_hyb = [
            r["metrics"]["hybrid_recv_norm_tau"][mk] - r["metrics"]["hybrid_ppr"][mk]
            for r in qa_records
        ]
        res_pure = summarize_cluster_inference(
            convs_all, diff_pure, null_value=0.0, estimand_name=f"C1a:RecvNormTau_minus_PPR:{mk}"
        )
        res_hyb = summarize_cluster_inference(
            convs_all, diff_hyb, null_value=0.0, estimand_name=f"C1b:HybridRecvNormTau_minus_HybridPPR:{mk}"
        )
        p_raw = [
            res_pure["sign_flip_primary"]["p_two_sided_pooled"],
            res_hyb["sign_flip_primary"]["p_two_sided_pooled"],
        ]
        p_holm = holm_bonferroni(p_raw)
        res_pure["holm_adjusted_p_flip"] = p_holm[0]
        res_hyb["holm_adjusted_p_flip"] = p_holm[1]
        confirmatory_c1[mk] = {
            "family_size_m": 2,
            "C1a_recv_norm_tau_utt_vs_ppr": res_pure,
            "C1b_hybrid_recv_norm_tau_vs_hybrid_ppr": res_hyb,
        }

    # EXPLORATORY paired contrasts vs Dense-Contextual (BH-FDR controlled)
    exp_vs_dense: dict[str, Any] = {}
    for mk in ("mrr", "recall_at_5"):
        ps = []
        keys = [m for m in MODULE_A_METHODS if m != "dense_contextual"]
        sub_d = {}
        for m_name in keys:
            diffs = [r["metrics"][m_name][mk] - r["metrics"]["dense_contextual"][mk] for r in qa_records]
            st = summarize_cluster_inference(
                convs_all, diffs, null_value=0.0, estimand_name=f"Exp:{m_name}_minus_Dense:{mk}"
            )
            sub_d[m_name] = st
            ps.append(st["sign_flip_primary"]["p_two_sided_pooled"])
        qs = benjamini_hochberg(ps)
        for m_name, qv in zip(keys, qs):
            sub_d[m_name]["bh_fdr_q_flip"] = qv
        exp_vs_dense[mk] = sub_d

    # Post-hoc Stratifications (MRR & Recall@5)
    strat_image: dict[str, Any] = {}
    for st_key in ("verified_image", "no_image", "unverified_caption_isolated"):
        sub = [r for r in qa_records if r["evidence_image_stratum"] == st_key]
        strat_image[st_key] = {
            "n_qa": len(sub),
            "mrr": _summarize_subset(sub, f"img_{st_key}", "mrr") if sub else {"n_qa": 0},
            "recall_at_5": _summarize_subset(sub, f"img_{st_key}", "recall_at_5") if sub else {"n_qa": 0},
        }

    strat_category: dict[str, Any] = {}
    for cat_id, cat_label in ((1, "cat1_multihop"), (2, "cat2_temporal"), (3, "cat3_commonsense"), (4, "cat4_singlehop")):
        sub = [r for r in qa_records if r["category"] == cat_id]
        strat_category[cat_label] = {
            "n_qa": len(sub),
            "mrr": _summarize_subset(sub, cat_label, "mrr") if sub else {"n_qa": 0},
            "recall_at_5": _summarize_subset(sub, cat_label, "recall_at_5") if sub else {"n_qa": 0},
        }

    strat_q_ent_overlap = {
        "overlap_entity_or_exact": {
            "n_qa": sum(1 for r in qa_records if r["has_q_ent_overlap"]),
            "frac": float(sum(1 for r in qa_records if r["has_q_ent_overlap"]) / max(1, len(qa_records))),
            "mrr": _summarize_subset([r for r in qa_records if r["has_q_ent_overlap"]], "q_ent_overlap", "mrr"),
            "recall_at_5": _summarize_subset([r for r in qa_records if r["has_q_ent_overlap"]], "q_ent_overlap", "recall_at_5"),
        },
        "zero_overlap": {
            "n_qa": sum(1 for r in qa_records if not r["has_q_ent_overlap"]),
            "frac": float(sum(1 for r in qa_records if not r["has_q_ent_overlap"]) / max(1, len(qa_records))),
            "mrr": _summarize_subset([r for r in qa_records if not r["has_q_ent_overlap"]], "q_ent_zero_overlap", "mrr"),
            "recall_at_5": _summarize_subset([r for r in qa_records if not r["has_q_ent_overlap"]], "q_ent_zero_overlap", "recall_at_5"),
        },
    }

    strat_temporal = {
        "clean_post_no_tok50_leak": {
            "n_qa": sum(1 for r in qa_records if not r["post_ev_token50_answer_leak"]),
            "mrr": _summarize_subset([r for r in qa_records if not r["post_ev_token50_answer_leak"]], "clean_post", "mrr"),
            "recall_at_5": _summarize_subset([r for r in qa_records if not r["post_ev_token50_answer_leak"]], "clean_post", "recall_at_5"),
        },
        "leaked_post_tok50": {
            "n_qa": sum(1 for r in qa_records if r["post_ev_token50_answer_leak"]),
            "mrr": _summarize_subset([r for r in qa_records if r["post_ev_token50_answer_leak"]], "leaked_post_tok50", "mrr"),
            "recall_at_5": _summarize_subset([r for r in qa_records if r["post_ev_token50_answer_leak"]], "leaked_post_tok50", "recall_at_5"),
        },
        "leaked_post_exact_answer": {
            "n_qa": sum(1 for r in qa_records if r["post_ev_exact_answer_leak"]),
            "mrr": _summarize_subset([r for r in qa_records if r["post_ev_exact_answer_leak"]], "leaked_post_exact", "mrr"),
            "recall_at_5": _summarize_subset([r for r in qa_records if r["post_ev_exact_answer_leak"]], "leaked_post_exact", "recall_at_5"),
        },
    }

    oracle_diag: dict[str, Any] | None = None
    if oracle_cutoff_diagnostic:
        oracle_diag = {
            "warning": (
                "STRICTLY DIAGNOSTIC ORACLE-CUTOFF COUNTERFACTUAL (uses last_ev_turn_idx "
                "post-hoc solely to measure net effect of post-evidence turns; NEVER "
                "reported as an online zero-leakage benchmark)."
            ),
            "mrr_delta_retro_minus_oracle_cutoff": {},
            "oracle_cutoff_mrr": {},
        }
        for m_name in MODULE_A_METHODS:
            vals_cut = [r["oracle_cutoff_metrics"][m_name]["mrr"] for r in qa_records]
            vals_diff = [r["metrics"][m_name]["mrr"] - r["oracle_cutoff_metrics"][m_name]["mrr"] for r in qa_records]
            oracle_diag["oracle_cutoff_mrr"][m_name] = summarize_cluster_inference(
                convs_all, vals_cut, null_value=0.0, estimand_name=f"OracleCut:{m_name}:mrr"
            )
            oracle_diag["mrr_delta_retro_minus_oracle_cutoff"][m_name] = summarize_cluster_inference(
                convs_all, vals_diff, null_value=0.0, estimand_name=f"RetroMinusOracle:{m_name}:mrr"
            )

    # Segregated Category 5 adversarial diagnostic (NEVER pooled with Cat 1-4!)
    cat5_segregated: dict[str, Any] | None = None
    if include_cat5_segregated:
        cat5_convs: list[str] = []
        cat5_mrr: dict[str, list[float]] = {m: [] for m in MODULE_A_METHODS}
        cat5_r5: dict[str, list[float]] = {m: [] for m in MODULE_A_METHODS}
        for conv_lbl in labels_all:
            sid = conv_lbl.sample_id
            conv_scores = scored_by_conv[sid]
            n_utt = len(next(iter(conv_scores.values()))["scores_utt"]["dense_contextual"])
            utt_pool = np.arange(n_utt, dtype=np.int64)
            for lbl in conv_lbl.qa_adversarial_cat5:
                if not lbl.has_valid_evidence:
                    continue
                cat5_convs.append(sid)
                sc_entry = conv_scores[lbl.qa_uid]
                for m_name in MODULE_A_METHODS:
                    ranked = rank_candidates_randomized(sc_entry["scores_utt"][m_name], utt_pool, rng)
                    met = compute_ranking_metrics(ranked, lbl.evidence_turn_indices)
                    cat5_mrr[m_name].append(met["mrr"])
                    cat5_r5[m_name].append(met["recall_at_5"])
        cat5_segregated = {
            "segregation_note": "Category 5 (446 unanswerable adversarial QAs) strictly segregated from Cat 1-4 primary analysis.",
            "n_qa": len(cat5_convs),
            "distractor_turn_mrr": {
                m: summarize_cluster_inference(cat5_convs, cat5_mrr[m], null_value=0.0, estimand_name=f"Cat5:{m}:mrr")
                for m in MODULE_A_METHODS
            },
            "distractor_turn_recall_at_5": {
                m: summarize_cluster_inference(cat5_convs, cat5_r5[m], null_value=0.0, estimand_name=f"Cat5:{m}:r5")
                for m in MODULE_A_METHODS
            },
        }

    return {
        "n_qa_primary_cat14": len(qa_records),
        "degeneracy_audit": degen_counts,
        "overall_by_metric": overall_by_metric,
        "confirmatory_c1": confirmatory_c1,
        "exploratory_vs_dense": exp_vs_dense,
        "stratified_by_image_provenance": strat_image,
        "stratified_by_category": strat_category,
        "stratified_by_query_entity_overlap": strat_q_ent_overlap,
        "stratified_by_temporal_leakage": strat_temporal,
        "oracle_cutoff_counterfactual_diagnostic": oracle_diag,
        "cat5_adversarial_segregated": cat5_segregated,
    }
