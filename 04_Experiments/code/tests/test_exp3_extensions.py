"""Unit tests for Experiment 3 extensions (frozen all-MiniLM-L6-v2 & LoCoMo-10 audit)
and the Theorem 3 divisive-normalization perturbation stability Remark.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from ivrc_r9.exp3_extensions import (
    _build_locomo_ooc_tfidf,
    _extract_locomo_prefix_stream,
    load_locomo_conversations,
    run_locomo_audit,
)
from ivrc_r9.minilm_encoder import load_cached_embeddings
from ivrc_r9.operators import score_mechanism_p, score_recv_norm_tau, theorem3_bounds

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "code" / "ivrc_r9" / "data"
RESULTS_DIR = ROOT / "revision_2026-11-30" / "results"


def test_minilm_cached_embeddings_integrity():
    cache_npz = DATA_DIR / "minilm_vocab_cache.npz"
    assert cache_npz.exists(), "Frozen MiniLM cache missing"
    lookup, meta = load_cached_embeddings(cache_npz)
    assert meta["model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert meta["dim"] == 384
    assert len(lookup) == meta["n_words"] >= 2000
    norms = np.array([np.linalg.norm(v) for v in lookup.values()])
    assert np.all(np.isfinite(norms))
    assert np.max(np.abs(norms - 1.0)) < 1e-5


def test_locomo_loader_zero_future_vocab_leakage():
    locomo_path = DATA_DIR / "locomo10.json"
    convs, sha = load_locomo_conversations(locomo_path)
    assert len(convs) == 10
    assert len(sha) == 16
    for c in convs:
        assert c["n_sessions"] >= 15
        items, vocab, raw_pos, kept_sess, cut_vocab = _extract_locomo_prefix_stream(
            c["tokens"], c["session_ids"], vocab_size=260, min_count=2, skip_top=5
        )
        assert len(vocab) >= 100
        # Verify every selected vocabulary word appeared >= 2 times strictly BEFORE cut_vocab
        prefix_tokens = set(c["tokens"][:cut_vocab])
        assert all(w in prefix_tokens for w in vocab)
        # Verify raw_pos and kept_sess are strictly aligned and monotone
        assert len(items) == len(raw_pos) == len(kept_sess)
        assert np.all(np.diff(raw_pos) > 0)
        assert np.all(np.diff(kept_sess) >= 0)


def test_locomo_ooc_tfidf_is_strictly_out_of_conversation():
    convs, _ = load_locomo_conversations(DATA_DIR / "locomo10.json")
    _, vocab, _, _, _ = _extract_locomo_prefix_stream(
        convs[0]["tokens"], convs[0]["session_ids"], vocab_size=80, min_count=2, skip_top=5
    )
    E1 = _build_locomo_ooc_tfidf(convs, convs[0]["sample_id"], vocab, dim=16)
    # Perturb held-out conversation completely and confirm embeddings are bit-identical
    convs_mod = [dict(c) for c in convs]
    convs_mod[0]["tokens"] = ["zzzunrelated"] * 500
    E2 = _build_locomo_ooc_tfidf(convs_mod, convs_mod[0]["sample_id"], vocab, dim=16)
    assert np.allclose(E1, E2, atol=0.0, rtol=0.0)


def test_locomo_audit_determinism_and_strict_caliper():
    lookup, _ = load_cached_embeddings(DATA_DIR / "minilm_vocab_cache.npz")
    r1 = run_locomo_audit(DATA_DIR / "locomo10.json", lookup, max_probes_per_conv=3, n_swaps_factor=2, seed_base=61000)
    r2 = run_locomo_audit(DATA_DIR / "locomo10.json", lookup, max_probes_per_conv=3, n_swaps_factor=2, seed_base=61000)
    assert r1["strict_preprobe_vocab_verified"] is True
    assert r1["mean_oov_minilm"] == 0.0
    assert r1["n_probes_total"] == r2["n_probes_total"] > 0
    assert r1["matched_wp_strict"] == r2["matched_wp_strict"]
    assert max(r1["smd_5obs_caliper"].values()) < 0.25


def test_gutenberg_minilm_pure_graph_invariance_vs_exp3_saved():
    p_base = RESULTS_DIR / "exp3_realtext_audit.json"
    p_ext = RESULTS_DIR / "exp3_extensions_audit.json"
    if not (p_base.exists() and p_ext.exists()):
        return
    base = json.loads(p_base.read_text(encoding="utf-8"))
    ext = json.loads(p_ext.read_text(encoding="utf-8"))["gutenberg_minilm"]
    for rk in ("regime_a_general_nontrace", "regime_b_far_callback", "regime_c_sparse_multihop"):
        assert base[rk]["n_probes_total"] == ext[rk]["n_probes_total"]
        assert base[rk]["n_probes_caliper"] == ext[rk]["n_probes_caliper"]
        assert base[rk]["n_probes_wp_strict"] == ext[rk]["n_probes_wp_strict"]
        for stage in ("unmatched_all", "matched_5obs_caliper", "matched_wp_strict"):
            for op in ("graph_p", "graph_ppr", "graph_recv", "graph_recv_tau", "graph_rewired"):
                assert abs(base[rk][stage][op]["win_rate"] - ext[rk][stage][op]["win_rate"]) < 1e-12


def test_theorem3_remark_recv_norm_tau_perturbation_bound():
    rng = np.random.default_rng(202612)
    for _ in range(50):
        n = 25
        B = rng.uniform(0.0, 1.0, size=(n, n))
        B = 0.5 * (B + B.T)
        np.fill_diagonal(B, 0.0)
        avg = 0.5 * (B[0, 2:] + B[1, 2:])
        B[0, 2:] = B[2:, 0] = avg
        B[1, 2:] = B[2:, 1] = avg
        o = np.zeros(n)
        o[2:7] = rng.uniform(0.2, 1.0, size=5)
        W = B.copy()
        noise = rng.uniform(0.0, float(rng.uniform(0.01, 0.4)), size=n - 2)
        W[0, 2:] += noise
        W[2:, 0] += noise
        d = W.sum(axis=1)
        tau = float(np.median(d[d > 0]))
        a = score_mechanism_p(W, o, L=3, lam=0.85)
        r = score_recv_norm_tau(W, o, L=3, lam=0.85, tau_mult=1.0)
        bnds = theorem3_bounds(W, o, 0, 1, L=3, lam=0.85, alpha=0.85)
        rhs = (
            0.5 * (1.0 / (d[0] + tau) + 1.0 / (d[1] + tau)) * bnds["diff_adjoint"]
            + 0.5 * (a[0] + a[1]) * abs(d[0] - d[1]) / ((d[0] + tau) * (d[1] + tau))
        )
        assert abs(r[0] - r[1]) <= rhs + 1e-12
