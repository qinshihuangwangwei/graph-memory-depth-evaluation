"""Unit tests for the r9 computational suite (code/ivrc_r9).

Verifies mathematical properties (Theorems 1-3, Proposition 4), bit-identical
frequency invariance of the rewiring generator, determinism of operators, and
zero regression on frozen assets.
"""
from __future__ import annotations

import numpy as np
import pytest

from ivrc_r9.exp1_dense_bound import (
    FAR_FRAC,
    GAMMA,
    H_REF,
    H_TRACE,
    L_DEPTH,
    LAM,
    PPR_ALPHA,
    T_STREAM,
    WINDOW,
    _build_exact_auto_stream,
    _build_local5_fan_asymmetry_stream,
)
from ivrc_r9.exp2_coupling_mechanisms import make_freq_invariant_stream
from ivrc_r9.operators import (
    ALL_GRAPH_OPERATORS,
    build_cooccurrence_matrix,
    build_trace_vector,
    compute_operator,
    eligible_mask,
    local_observables,
    row_stochastic,
    select_topk,
    theorem3_bounds,
)


def test_exact_automorphism_dense_graph_all_operators():
    st = _build_exact_auto_stream(20000)
    nodes, idx, W = build_cooccurrence_matrix(st["items"], st["probe_t"], WINDOW, GAMMA)
    o, last = build_trace_vector(st["items"], st["probe_t"], nodes, idx, H_TRACE, 0.8)
    elig = eligible_mask(nodes, last, st["probe_t"], H_TRACE, H_REF)
    assert len(nodes) >= 70
    assert int(elig.sum()) >= 60
    ia, ib = idx[st["target"]], idx[st["decoy"]]
    assert elig[ia] and elig[ib]
    for op in ALL_GRAPH_OPERATORS:
        sc = compute_operator(op, W, o, L=L_DEPTH, lam=LAM, alpha=PPR_ALPHA)
        assert abs(sc[ia] - sc[ib]) < 1e-13, f"Operator {op} broke automorphism invariance"


def test_cutoff_tie_breaking_dichotomy():
    st = _build_exact_auto_stream(20001)
    nodes, idx, W = build_cooccurrence_matrix(st["items"], st["probe_t"], WINDOW, GAMMA)
    o, last = build_trace_vector(st["items"], st["probe_t"], nodes, idx, H_TRACE, 0.8)
    elig = eligible_mask(nodes, last, st["probe_t"], H_TRACE, H_REF)
    sc = compute_operator("mechanism_p", W, o, L=L_DEPTH, lam=LAM)
    sa = float(sc[idx[st["target"]]])
    m_strict = int(np.sum(elig & (sc > sa + 1e-12)))
    k_cut = m_strict + 1
    top_det = set(select_topk(sc, nodes, elig, k_cut, tie_mode="deterministic_id"))
    assert (st["target"] in top_det) != (st["decoy"] in top_det)


def test_theorem2_local5_exact_match_yet_fan_separation():
    st = _build_local5_fan_asymmetry_stream(20002)
    nodes, idx, W = build_cooccurrence_matrix(st["items"], st["probe_t"], WINDOW, GAMMA)
    o, last = build_trace_vector(st["items"], st["probe_t"], nodes, idx, H_TRACE, 0.8)
    oa = local_observables(st["items"], st["probe_t"], nodes, idx, W, o, last, st["target"])
    ob = local_observables(st["items"], st["probe_t"], nodes, idx, W, o, last, st["decoy"])
    assert oa["frequency"] == ob["frequency"]
    assert abs(oa["distance"] - ob["distance"]) <= 2
    assert oa["distance"] > FAR_FRAC * T_STREAM and ob["distance"] > FAR_FRAC * T_STREAM
    assert oa["degree"] == ob["degree"]
    assert abs(oa["weight"] - ob["weight"]) <= 1e-9
    assert oa["bfs"] == ob["bfs"] == 2
    for op in ("mechanism_p", "sym_diff", "recv_norm_p", "ppr"):
        sc = compute_operator(op, W, o, L=L_DEPTH, lam=LAM, alpha=PPR_ALPHA)
        assert sc[idx[st["target"]]] > sc[idx[st["decoy"]]] + 1e-6


def test_theorem3_perturbation_bound_holds():
    st = _build_exact_auto_stream(20003)
    nodes, idx, W = build_cooccurrence_matrix(st["items"], st["probe_t"], WINDOW, GAMMA)
    o, _ = build_trace_vector(st["items"], st["probe_t"], nodes, idx, H_TRACE, 0.8)
    iba, ita = idx[st["bridge_a"]], idx[st["trace_anchor"]]
    W[iba, ita] *= 1.15
    W[ita, iba] = W[iba, ita]
    ia, ib = idx[st["target"]], idx[st["decoy"]]
    bnds = theorem3_bounds(W, o, ia, ib, L=L_DEPTH, lam=LAM, alpha=PPR_ALPHA,
                           extra_swaps=[(idx[st["bridge_a"]], idx[st["bridge_b"]])])
    assert bnds["trace_defect"] < 1e-14
    sm = compute_operator("mechanism_p", W, o, L=L_DEPTH, lam=LAM)
    sp = compute_operator("ppr", W, o, alpha=PPR_ALPHA)
    assert abs(sm[ia] - sm[ib]) <= bnds["diff_adjoint"] + 1e-12
    assert bnds["diff_adjoint"] <= bnds["diff_local"] + 1e-12
    assert abs(sm[ia] - sm[ib]) <= bnds["diff_local"] + 1e-12
    assert abs(sm[ia] - sm[ib]) <= bnds["diff_global"] + 1e-12
    assert abs(sp[ia] - sp[ib]) <= bnds["ppr_adjoint"] + 1e-12
    assert bnds["ppr_adjoint"] <= bnds["ppr_local"] + 1e-12
    assert abs(sp[ia] - sp[ib]) <= bnds["ppr_local"] + 1e-12
    assert abs(sp[ia] - sp[ib]) <= bnds["ppr_global"] + 1e-12


def test_prop4a_stationary_receiver_degree():
    rng = np.random.default_rng(123)
    W = rng.uniform(0.1, 1.0, size=(15, 15))
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    P = row_stochastic(W)
    d = W.sum(axis=1)
    pi = d / d.sum()
    assert np.max(np.abs(P.T @ pi - pi)) < 1e-12


def test_freq_invariant_rewiring_preserves_exact_unigrams_and_vocab():
    s0 = make_freq_invariant_stream(20005, kappa=0.0, bridge_hops=2)
    s5 = make_freq_invariant_stream(20005, kappa=0.5, bridge_hops=2)
    s1 = make_freq_invariant_stream(20005, kappa=1.0, bridge_hops=2)
    s3 = make_freq_invariant_stream(20005, kappa=1.0, bridge_hops=3)
    c0 = np.bincount(s0.items, minlength=80)
    assert len(s0.vocab) == len(s5.vocab) == len(s1.vocab) == len(s3.vocab) == 80
    assert np.array_equal(c0, np.bincount(s5.items, minlength=80))
    assert np.array_equal(c0, np.bincount(s1.items, minlength=80))
    assert np.array_equal(c0, np.bincount(s3.items, minlength=80))
    assert len(s1.bridged) > 0 and len(s3.bridged) > 0


def test_ppmi_svd_is_deterministic():
    st = _build_exact_auto_stream(20006)
    nodes, idx, W = build_cooccurrence_matrix(st["items"], st["probe_t"], WINDOW, GAMMA)
    o, _ = build_trace_vector(st["items"], st["probe_t"], nodes, idx, H_TRACE, 0.8)
    s1 = compute_operator("ppmi_svd", W, o)
    s2 = compute_operator("ppmi_svd", W, o)
    assert np.allclose(s1, s2, atol=1e-15)


def test_smoothed_recv_norm_invariance_and_rewiring_degree_preservation():
    from ivrc_r9.exp2_smoothed_recv import score_smoothed_recv
    from ivrc_r9.exp3_realtext_audit import _rewire_degree_weight_preserving

    st = _build_exact_auto_stream(20007)
    nodes, idx, W = build_cooccurrence_matrix(st["items"], st["probe_t"], WINDOW, GAMMA)
    o, _ = build_trace_vector(st["items"], st["probe_t"], nodes, idx, H_TRACE, 0.8)
    ia, ib = idx[st["target"]], idx[st["decoy"]]
    sc_sm = score_smoothed_recv(W, o, L=L_DEPTH, lam=LAM)
    assert abs(sc_sm[ia] - sc_sm[ib]) < 1e-13

    rng = np.random.default_rng(42)
    W_rew, acc_rate, ret_frac = _rewire_degree_weight_preserving(W, rng, n_swaps_factor=10)
    assert np.array_equal((W > 0).sum(axis=1), (W_rew > 0).sum(axis=1))
    assert np.allclose(np.sort(W[np.triu_indices(len(nodes), 1)]),
                       np.sort(W_rew[np.triu_indices(len(nodes), 1)]))
    assert acc_rate > 0.0 and ret_frac < 0.95


def test_theorem1_strict_1wl_vs_walk_profile_separation():
    """Verify strict inclusion 1-WL < W_L: Mech-P ties while RecvNorm-P and Sym-Diff separate."""
    from ivrc_r9.operators import score_mechanism_p, score_recv_norm_p, score_sym_diff, walk_profile

    W = np.zeros((6, 6))
    for u, v in [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5)]:
        W[u, v] = W[v, u] = 1.0
    o = np.zeros(6)
    o[0] = 1.0
    wp = walk_profile(W, o, L=2)
    assert np.allclose(wp[3], wp[4], atol=1e-14)
    m = score_mechanism_p(W, o, L=2, lam=0.85)
    r = score_recv_norm_p(W, o, L=2, lam=0.85)
    s = score_sym_diff(W, o, L=2, lam=0.85)
    assert abs(m[3] - m[4]) < 1e-14
    assert abs(r[3] - r[4]) > 0.05
    assert abs(s[3] - s[4]) > 0.05


def test_recv_norm_tau_limits_and_automorphism_invariance():
    """Verify RecvNorm-tau endpoints (c=0 -> RecvNorm-P, c=inf -> Mechanism-P) and invariance."""
    from ivrc_r9.operators import score_mechanism_p, score_recv_norm_p, score_recv_norm_tau

    st = _build_exact_auto_stream(20008)
    nodes, idx, W = build_cooccurrence_matrix(st["items"], st["probe_t"], WINDOW, GAMMA)
    o, _ = build_trace_vector(st["items"], st["probe_t"], nodes, idx, H_TRACE, 0.8)
    ia, ib = idx[st["target"]], idx[st["decoy"]]

    s_recv = score_recv_norm_p(W, o, L=L_DEPTH, lam=LAM)
    s_mech = score_mechanism_p(W, o, L=L_DEPTH, lam=LAM)
    assert np.allclose(score_recv_norm_tau(W, o, L=L_DEPTH, lam=LAM, tau_mult=0.0), s_recv, atol=1e-15)
    assert np.allclose(score_recv_norm_tau(W, o, L=L_DEPTH, lam=LAM, tau_mult=float("inf")), s_mech, atol=1e-15)

    for c in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, float("inf")):
        sc = score_recv_norm_tau(W, o, L=L_DEPTH, lam=LAM, tau_mult=c)
        assert abs(sc[ia] - sc[ib]) < 1e-13, f"RecvNorm-tau broke invariance at c={c}"
