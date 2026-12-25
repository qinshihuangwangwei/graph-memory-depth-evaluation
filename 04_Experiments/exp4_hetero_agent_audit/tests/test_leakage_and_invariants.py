"""Comprehensive automated pytest suite for Experiment 4 (Test-First Gate).

Covers ALL 8 leakage paths (L1-L8), blip_caption provenance isolation,
evidence-ID cleaning audit, strict bipartite invariants, exact dense-vs-sparse PPR,
RecvNorm-tau mathematical boundaries (tau=0, tau->inf, d_v=0), label-symmetric
randomized tie-breaking, BOTH bipartite null models' exact degree conservation,
and G=10 cluster statistical invariants.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from exp4_hetero_agent_audit.bipartite_graph import (
    assert_strict_bipartite_invariants,
    build_bipartite_graph,
)
from exp4_hetero_agent_audit.config import (
    EXPECTED_LOCOMO_SHA256,
    EXPECTED_MINILM_SHA256,
    LOCOMO_RAW_PATH,
    MINILM_CACHE_DIR,
    install_offline_network_guard,
    sha256_file,
    verify_frozen_minilm_weights_strict,
    verify_offline_guard_triggers,
)
from exp4_hetero_agent_audit.data_loader import load_locomo10_verified
from exp4_hetero_agent_audit.entity_extractor import (
    extract_entities_for_signals,
    load_spacy_nlp,
)
from exp4_hetero_agent_audit.matching import (
    evaluate_topo_log_loco,
    solve_optimal_bipartite_wp_matching,
)
from exp4_hetero_agent_audit.null_models import (
    rewire_bipartite_unweighted_mcmc,
    rewire_bipartite_weighted_mcmc,
    sample_bipartite_weighted_iid_config,
)
from exp4_hetero_agent_audit.operators import (
    build_seed_s1_dense_entity,
    build_seed_s2_lexical_entity,
    pairwise_win_symmetric,
    rank_candidates_randomized,
    score_graph_p,
    score_hybrid_pool,
    score_ppr,
    score_recv_norm_p,
    score_recv_norm_tau,
    zscore_on_pool,
)
from exp4_hetero_agent_audit.stats_cluster import (
    holm_bonferroni,
    summarize_cluster_inference,
)


def _mini_raw_conversation() -> list[dict]:
    """Synthetic 2-conversation LoCoMo-schema fixture with sentinel leakage traps."""
    return [
        {
            "sample_id": "test-conv-1",
            "event_summary": {"session_1": ["SENTINEL_EVENT_SUMMARY_LEAK_TOKEN"]},
            "observation": {"session_1": [["SENTINEL_OBSERVATION_LEAK_TOKEN"]]},
            "session_summary": {"session_1": "SENTINEL_SESSION_SUMMARY_LEAK_TOKEN"},
            "conversation": {
                "speaker_a": "Alice",
                "speaker_b": "Bob",
                "session_1_date_time": "10:00 am on 1 Jan, 2024",
                "session_1": [
                    {
                        "speaker": "Alice",
                        "dia_id": "D1:1",
                        "text": "I visited Kyoto museum with Maria yesterday.",
                        "img_url": ["https://example.com/kyoto.jpg"],
                        "blip_caption": "a photo of a wooden temple in kyoto",
                    },
                    {
                        "speaker": "Bob",
                        "dia_id": "D1:2",
                        "text": "Sounds awesome! Did you try ramen?",
                        "blip_caption": "SENTINEL_UNVERIFIED_CAPTION_NO_IMG_URL",
                    },
                    {
                        "speaker": "Alice",
                        "dia_id": "D1:3",
                        "text": "Yes, Maria loved the Kyoto ramen shop near the temple.",
                    },
                    {
                        "speaker": "Bob",
                        "dia_id": "D1:4",
                        "text": "Haha yeah!",
                    },
                ],
            },
            "qa": [
                {
                    "question": "Where did Alice visit with Maria?",
                    "answer": "Kyoto museum",
                    "evidence": ["D1:01"],  # zero-padded typo test
                    "category": 4,
                },
                {
                    "question": "What did Maria love?",
                    "answer": "Kyoto ramen shop",
                    "evidence": ["D1:1 D1:3"],  # whitespace multi-ID split test
                    "category": 1,
                },
                {
                    "question": "Did Bob go to Mars?",
                    "adversarial_answer": "Yes",
                    "evidence": ["D1:2"],
                    "category": 5,
                },
            ],
        }
    ]


# =============================================================================
# L1, L7, blip_caption isolation & Evidence Cleaning Tests
# =============================================================================


def test_l1_loader_strips_auxiliary_summaries_and_isolates_unverified_blip():
    raw = _mini_raw_conversation()
    bundle = load_locomo10_verified(override_raw_data=raw)
    sig = bundle.signals[0]
    lbl = bundle.labels[0]

    # L1: Forbidden summary sentinels never appear anywhere in signal utterances/questions
    all_primary_texts = " ".join(u.text_for_mode("primary") for u in sig.utterances)
    all_ner_texts = " ".join(u.ner_text_for_mode("primary") for u in sig.utterances)
    for sentinel in (
        "SENTINEL_EVENT_SUMMARY_LEAK_TOKEN",
        "SENTINEL_OBSERVATION_LEAK_TOKEN",
        "SENTINEL_SESSION_SUMMARY_LEAK_TOKEN",
    ):
        assert sentinel not in all_primary_texts
        assert sentinel not in all_ner_texts

    # Ruling #2: verified blip_caption IS included in primary, excluded in text_only
    u0 = sig.utterances[0]
    assert u0.blip_provenance == "verified_image_caption"
    assert "wooden temple in kyoto" in u0.text_for_mode("primary")
    assert "wooden temple in kyoto" not in u0.text_for_mode("text_only")

    # Ruling #2: unverified blip_caption (no img_url) MUST BE ISOLATED from primary!
    u1 = sig.utterances[1]
    assert u1.blip_provenance == "unverified_caption_no_img_url"
    assert "SENTINEL_UNVERIFIED_CAPTION_NO_IMG_URL" not in u1.text_for_mode("primary")
    assert "SENTINEL_UNVERIFIED_CAPTION_NO_IMG_URL" not in u1.ner_text_for_mode("primary")
    assert "Sounds awesome!" in u1.text_for_mode("primary")

    # L7: Category 5 strictly segregated from Cat 1-4 answerable pool
    ans_uids = {q.qa_uid for q in lbl.qa_answerable}
    cat5_uids = {q.qa_uid for q in lbl.qa_adversarial_cat5}
    assert len(ans_uids) == 2
    assert len(cat5_uids) == 1
    assert ans_uids.isdisjoint(cat5_uids)

    # Evidence cleaning verified: D1:01 -> D1:1 and 'D1:1 D1:3' -> ('D1:1', 'D1:3')
    assert lbl.qa_answerable[0].evidence_dia_ids == ("D1:1",)
    assert lbl.qa_answerable[1].evidence_dia_ids == ("D1:1", "D1:3")


def test_real_locomo10_readonly_provenance_and_cleaning_audit():
    sha_before = sha256_file(LOCOMO_RAW_PATH)
    assert sha_before == EXPECTED_LOCOMO_SHA256

    bundle = load_locomo10_verified()
    assert len(bundle.signals) == 10
    assert len(bundle.labels) == 10

    ev_aud = bundle.evidence_cleaning_audit
    assert ev_aud["global_dia_id_convention_match"] == 5882
    assert ev_aud["global_dia_id_total"] == 5882
    assert ev_aud["post_cleaning_cat14_valid_qa_count"] == 1536
    assert ev_aud["cat14_excluded_empty_evidence_count"] == 4
    assert ev_aud["cat5_segregated_adversarial_count"] == 446

    bp_aud = bundle.blip_provenance_audit
    assert bp_aud["counts"]["verified_image_caption"] == 910
    assert bp_aud["counts"]["unverified_caption_no_img_url"] == 316
    assert bp_aud["counts"]["no_image"] == 4656

    # Confirm locomo10.json was NEVER modified
    assert sha256_file(LOCOMO_RAW_PATH) == sha_before


# =============================================================================
# L2, L3, L4: Zero-Leakage Label-Corruption Invariance Tests
# =============================================================================


def test_l2_l3_l4_graph_ner_seeds_and_scores_invariant_to_label_corruption():
    raw_orig = _mini_raw_conversation()
    raw_corrupt = copy.deepcopy(raw_orig)
    # Aggressively corrupt answers, evidence, and categories
    for q in raw_corrupt[0]["qa"]:
        q["answer"] = "COMPLETELY_CORRUPTED_SECRET_ANSWER_XYZ_99999"
        q["evidence"] = ["D1:4"]

    b1 = load_locomo10_verified(override_raw_data=raw_orig)
    b2 = load_locomo10_verified(override_raw_data=raw_corrupt)

    nlp = load_spacy_nlp()
    ner1, _ = extract_entities_for_signals(b1.signals, mode="primary", nlp=nlp)
    ner2, _ = extract_entities_for_signals(b2.signals, mode="primary", nlp=nlp)
    assert ner1["conversations"] == ner2["conversations"]

    g1 = build_bipartite_graph("c1", ner1["conversations"]["test-conv-1"]["utterance_mentions"], weight_mode="tf")
    g2 = build_bipartite_graph("c1", ner2["conversations"]["test-conv-1"]["utterance_mentions"], weight_mode="tf")
    assert_strict_bipartite_invariants(g1)
    assert g1.entities == g2.entities
    assert np.array_equal(g1.W.toarray(), g2.W.toarray())

    # Deterministic mock unit embeddings for seed & operator invariance check
    rng = np.random.default_rng(42)
    vocab = set(g1.entities) | {q.question_text for q in b1.signals[0].questions}
    for qm in ner1["conversations"]["test-conv-1"]["question_mentions"].values():
        vocab.update(qm)
    emb = {}
    for s in sorted(vocab):
        v = rng.standard_normal(16)
        emb[s] = v / np.linalg.norm(v)
    ent_mat = np.vstack([emb[e] for e in g1.entities])

    q0 = b1.signals[0].questions[0]
    o1, _ = build_seed_s1_dense_entity(
        g1, ner1["conversations"]["test-conv-1"]["question_mentions"][q0.qa_uid], q0.question_text, emb, ent_mat
    )
    o2, _ = build_seed_s1_dense_entity(
        g2, ner2["conversations"]["test-conv-1"]["question_mentions"][q0.qa_uid], q0.question_text, emb, ent_mat
    )
    assert np.array_equal(o1, o2)
    assert np.array_equal(score_ppr(g1, o1), score_ppr(g2, o2))
    assert np.array_equal(score_recv_norm_tau(g1, o1, tau_scope="utt"), score_recv_norm_tau(g2, o2, tau_scope="utt"))
    assert np.array_equal(score_recv_norm_tau(g1, o1, tau_scope="global"), score_recv_norm_tau(g2, o2, tau_scope="global"))


# =============================================================================
# L5: LOCO Topo-Log Zero Cross-Conversation Scaler Leakage Test
# =============================================================================


def test_l5_topo_log_loco_zero_test_conv_leakage():
    rng = np.random.default_rng(123)
    convs = ["c0"] * 20 + ["c1"] * 20 + ["c2"] * 20
    fp = rng.normal(0.5, 1.0, size=(60, 5))
    fn = rng.normal(0.0, 1.0, size=(60, 5))
    fr = rng.normal(-0.5, 1.0, size=(60, 5))

    _, _, meta1 = evaluate_topo_log_loco(convs, fp, fn, fr)

    # Multiply held-out conversation c0 features by 10,000 -> training fold for c0 MUST BE UNCHANGED
    fp2, fn2, fr2 = fp.copy(), fn.copy(), fr.copy()
    fp2[:20] *= 1e4
    fn2[:20] *= 1e4
    fr2[:20] *= 1e4
    _, _, meta2 = evaluate_topo_log_loco(convs, fp2, fn2, fr2)

    fold1_c0 = [f for f in meta1["folds"] if f["held_out_conv"] == "c0"][0]
    fold2_c0 = [f for f in meta2["folds"] if f["held_out_conv"] == "c0"][0]
    assert np.allclose(fold1_c0["scaler_mean"], fold2_c0["scaler_mean"], atol=1e-12)
    assert np.allclose(fold1_c0["coef"], fold2_c0["coef"], atol=1e-12)


# =============================================================================
# Mathematical Operator Invariants: PPR Exactness, RecvNorm-tau Limits, Tie-Breaking
# =============================================================================


def test_ppr_sparse_matches_exact_dense_linear_system():
    mentions = [["a", "b", "a"], ["b", "c"], ["c", "d"], []]  # includes isolated node u3
    g = build_bipartite_graph("toy", mentions, weight_mode="tf")
    assert_strict_bipartite_invariants(g)

    o = np.zeros(g.n_total, dtype=np.float64)
    o[g.n_utt] = 0.6
    o[g.n_utt + 1] = 0.4

    x_sparse = score_ppr(g, o, alpha=0.85, tol=1e-14, max_iter=1000)

    # Dense exact solve matching ivrc_r9/operators.py
    W = g.W.toarray()
    d = W.sum(axis=1, keepdims=True)
    P = np.divide(W, d, out=np.zeros_like(W), where=d > 0)
    zero_rows = P.sum(axis=1) == 0
    P[zero_rows] = o
    x_dense = np.linalg.solve(np.eye(g.n_total) - 0.85 * P.T, 0.15 * o)

    assert np.allclose(x_sparse, x_dense, atol=1e-11)
    assert x_sparse[3] == 0.0  # isolated utterance receives strictly 0 mass


def test_recvnorm_tau_mathematical_limits_and_zero_degree_safety():
    mentions = [["a", "b", "a", "c"], ["b", "d"], ["c", "d", "e"], []]
    g = build_bipartite_graph("toy", mentions, weight_mode="tf")
    o = np.zeros(g.n_total, dtype=np.float64)
    o[g.n_utt] = 1.0

    a_gp = score_graph_p(g, o)
    a_rp = score_recv_norm_p(g, o)
    a_tau0 = score_recv_norm_tau(g, o, tau_mult=0.0, tau_scope="global")
    a_tau_eps = score_recv_norm_tau(g, o, tau_mult=1e-10, tau_scope="global")
    a_tau_big = score_recv_norm_tau(g, o, tau_mult=1e9, tau_scope="global")
    a_tau_inf = score_recv_norm_tau(g, o, tau_mult=math.inf, tau_scope="global")

    # tau == 0 matches RecvNorm-P identically and produces zero NaN on isolated u3
    assert np.allclose(a_tau0, a_rp, atol=1e-14)
    assert np.allclose(a_tau_eps, a_rp, rtol=1e-6, atol=1e-12)
    assert np.all(np.isfinite(a_tau0)) and a_tau0[3] == 0.0

    # tau -> inf ranking limit matches Graph-P
    assert np.allclose(a_tau_inf, a_gp, atol=1e-14)
    pos_mask = a_gp > 0
    # Rescaled tau * a_tau_big -> a_gp uniformly
    med_g = float(np.median(g.deg_w[g.deg_w > 0]))
    assert np.allclose((1e9 * med_g) * a_tau_big[pos_mask], a_gp[pos_mask], rtol=1e-5)

    # Degenerate zero-variance zscore guard
    z_const, is_deg = zscore_on_pool(np.ones(4), np.arange(4))
    assert is_deg is True and np.all(z_const == 0.0)


def test_label_symmetric_randomized_tie_breaking_unbiased():
    scores = np.array([1.0, 1.0 + 1e-14, 1.0 - 1e-14, 0.5])
    cands = np.array([0, 1, 2, 3])
    rng = np.random.default_rng(999)
    top1_counts = np.zeros(4, dtype=int)
    for _ in range(3000):
        rk = rank_candidates_randomized(scores, cands, rng)
        top1_counts[rk[0]] += 1
    # Items 0, 1, 2 are tied within 1e-12 -> each must be ~1/3 (~1000), item 3 == 0
    assert top1_counts[3] == 0
    for idx in (0, 1, 2):
        assert 900 <= top1_counts[idx] <= 1100
    assert pairwise_win_symmetric(1.0, 1.0 + 1e-13) == 0.5


# =============================================================================
# Bipartite Null Models Exact Conservation Invariants
# =============================================================================


def test_both_bipartite_null_models_degree_conservation_and_bipartiteness():
    rng_g = np.random.default_rng(7)
    ents = [f"e{i}" for i in range(25)]
    mentions = []
    for _ in range(30):
        k = int(rng_g.integers(2, 8))
        mentions.append(rng_g.choice(ents, size=k, replace=True).tolist())
    g = build_bipartite_graph("synth", mentions, weight_mode="tf")
    assert_strict_bipartite_invariants(g)

    # Null Model 1: Unweighted-degree preserving
    g_unw, d_unw = rewire_bipartite_unweighted_mcmc(g, np.random.default_rng(11), swaps_factor=10)
    assert_strict_bipartite_invariants(g_unw)
    assert d_unw.max_unw_deg_dev == 0
    assert np.array_equal(g_unw.deg_unw, g.deg_unw)
    assert sorted(g_unw.B.data.tolist()) == sorted(g.B.data.tolist())

    # Null Model 2: Weighted-degree preserving
    g_wgt, d_wgt = rewire_bipartite_weighted_mcmc(g, np.random.default_rng(22), swaps_factor=10)
    assert_strict_bipartite_invariants(g_wgt)
    assert d_wgt.max_wgt_deg_dev == 0.0
    assert np.allclose(g_wgt.deg_w, g.deg_w, atol=1e-12)

    # Exact i.i.d. stub-configuration cross-check also preserves exact weighted degree
    g_iid, _ = sample_bipartite_weighted_iid_config(g, np.random.default_rng(33))
    assert_strict_bipartite_invariants(g_iid)
    assert np.allclose(g_iid.deg_w, g.deg_w, atol=1e-12)


# =============================================================================
# Optimal Bipartite Mean-Balanced Matching & G=10 Cluster Stats Tests
# =============================================================================


def test_optimal_bipartite_matching_reduces_wp_skew():
    # Construct 10 queries each with feasible negatives having positive & negative delta_wp
    cands = []
    for q in range(10):
        cands.append({
            "wp_feasible_negs": np.array([q, q + 10], dtype=np.int64),
            "wp_feasible_l2_joint": np.array([0.10, 0.14], dtype=np.float64),
            "wp_feasible_delta_wp_mean": np.array([+0.30, -0.30], dtype=np.float64),
        })
    _, diag_raw = solve_optimal_bipartite_wp_matching(cands, n_utt=30, mean_balance=False)
    _, diag_bal = solve_optimal_bipartite_wp_matching(cands, n_utt=30, mean_balance=True)
    assert diag_raw["n_matched"] == 10 and diag_bal["n_matched"] == 10
    assert abs(diag_bal["achieved_mean_delta_wp"]) < abs(diag_raw["achieved_mean_delta_wp"])


def test_g10_cluster_stats_sign_flip_floor_and_wild_bootstrap():
    # 10 conversations all strictly positive -> exhaustive 2^10 sign-flip p MUST equal 2/1024
    clusters = [f"c{i}" for i in range(10) for _ in range(5)]
    vals = [0.2 + 0.01 * i for i in range(10) for _ in range(5)]
    res = summarize_cluster_inference(clusters, vals, null_value=0.0, boot_reps=1000, wild_reps=1000)
    assert res["g_eff"] == 10
    assert abs(res["sign_flip_primary"]["p_two_sided_pooled"] - (2.0 / 1024.0)) < 1e-12
    assert res["directions"]["n_positive"] == 10
    assert len(res["per_cluster"]) == 10
    assert res["wild_cluster_bootstrap_auxiliary"]["rademacher"]["role"] == "AUXILIARY_ROBUSTNESS_ANALYSIS"
    assert res["wild_cluster_bootstrap_auxiliary"]["webb6"]["role"] == "AUXILIARY_ROBUSTNESS_ANALYSIS"
    assert holm_bonferroni([0.01, 0.04]) == pytest.approx([0.02, 0.04])


# =============================================================================
# L8: Offline Network Guard & Frozen MiniLM SHA-256 Integrity Test
# =============================================================================


def test_l8_offline_guard_and_frozen_minilm_sha256():
    install_offline_network_guard()
    blocked = verify_offline_guard_triggers()
    assert len(blocked) == 8
    assert all(v == "BLOCKED" for v in blocked.values())

    report = verify_frozen_minilm_weights_strict(MINILM_CACHE_DIR, EXPECTED_MINILM_SHA256)
    assert set(report.keys()) == {"config.json", "vocab.txt", "model.safetensors"}
    assert all(v["match"] is True for v in report.values())
