"""Expanded Experiment 3 (Gutenberg-38, G >= 30 across Regimes A/B/C) +
LoCoMo-10 Closed-Vocabulary Per-Probe With-Replacement Mean-Balanced WP* Audit.

Strict methodological guarantees:
  1. 100% offline execution under Python stdlib network guard; all 44 Gutenberg texts
     and frozen 384-D MiniLM cache verified against 64-char SHA-256 checksums.
  2. Evaluated operator parameters strictly fixed across all matching sweeps:
     GAMMA=0.9, BETA=0.8, L_OP=3, LAM_OP=0.85, ALPHA_PPR=0.85, 3-draw rewiring.
  3. Zero future-token leakage asserted for 100% of probes (`raw_pos[t] >= cut_vocab`).
  4. Cluster-consistent inference:
       - G_eff <= 20: exact 2^G_eff sign-flip enumeration under H0_sym
       - G_eff >  20: fixed-seed Monte Carlo cluster sign-flip (B = 100,000,
                      conservative (c+1)/(B+1), seed=20261209) under H0_sym
       - Always corroborated by CR1 cluster-t (df=G_eff-1), cluster bootstrap
         (B=10,000), null-centered cluster bootstrap, and conservative dual-CI TOST
         (±0.05 primary analytical margin, ±0.03 strict sensitivity reference).
  5. Closed-vocabulary LoCoMo-10 Mean-Balanced WP* uses strictly win-credit-blind
     with-replacement per-probe Lagrangian tilting + coordinate swaps within each
     conversation (no global bipartite matching across dynamic prefix graphs G_t).
"""
from __future__ import annotations

import csv
import hashlib
import http.client
import json
import socket
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from ivrc.stats import benjamini_hochberg, holm
from ivrc_r9.cluster_stats import summarize_probe_slice_cluster
from ivrc_r9.exp3_extensions import (
    _build_locomo_ooc_tfidf,
    _embed_matrix_for_vocab,
    _extract_locomo_prefix_stream,
    _score_sem_centroid,
    _win,
    _zscore_on_elig,
    load_locomo_conversations,
)
from ivrc_r9.exp3_realtext_audit import (
    _build_out_of_book_embeddings_fast,
    _extract_prefix_vocab_stream,
    _precompute_book_contexts,
    _rewire_degree_weight_preserving,
    _smd,
)
from ivrc_r9.gutenberg_extended_corpus import (
    EXTENDED_CORPUS_FILES,
    load_extended_gutenberg_tokens,
)
from ivrc_r9.minilm_encoder import load_cached_embeddings
from ivrc_r9.operators import (
    bfs_distances_from_trace,
    build_cooccurrence_matrix,
    build_trace_vector,
    eligible_mask,
    score_mechanism_p,
    score_ppr,
    score_recv_norm_p,
    score_recv_norm_tau,
    walk_profile,
)

FNAMES = ("log_freq", "log_dist", "log_deg", "log_weight", "bfs_dist")
GAMMA = 0.9
BETA = 0.8
L_OP = 3
LAM_OP = 0.85
ALPHA_PPR = 0.85
CALIPER_5OBS_INF = 0.45
MAX_L_MATCH = 8


def _install_offline_guard() -> None:
    def _blocked(name: str):
        def _fn(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError(f"OFFLINE_GUARD: network access via {name} is strictly forbidden.")
        return _fn

    urllib.request.urlopen = _blocked("urllib.request.urlopen")  # type: ignore[assignment]
    urllib.request.urlretrieve = _blocked("urllib.request.urlretrieve")  # type: ignore[assignment]
    http.client.HTTPConnection.connect = _blocked("http.client.HTTPConnection.connect")  # type: ignore[assignment]
    http.client.HTTPSConnection.connect = _blocked("http.client.HTTPSConnection.connect")  # type: ignore[assignment]
    socket.create_connection = _blocked("socket.create_connection")  # type: ignore[assignment]
    socket.socket.connect = _blocked("socket.socket.connect")  # type: ignore[assignment]
    socket.socket.connect_ex = _blocked("socket.socket.connect_ex")  # type: ignore[assignment]
    socket.getaddrinfo = _blocked("socket.getaddrinfo")  # type: ignore[assignment]


def _eval_topo_logistic_cluster(
    docs: list[str],
    feats_pos: np.ndarray,
    feats_neg: np.ndarray,
    feats_rand: np.ndarray,
) -> dict[str, Any]:
    if len(docs) == 0:
        return {"n": 0, "g_eff": 0, "win_rate_pooled": None}
    doc_arr = np.array(docs)
    ud = sorted(set(docs))
    dlist: list[str] = []
    vlist: list[float] = []
    for hd in ud:
        tr = doc_arr != hd
        te = doc_arr == hd
        if tr.sum() < 5 or te.sum() == 0:
            continue
        X_tr = np.vstack([feats_pos[tr], feats_rand[tr]])
        y_tr = np.concatenate([np.ones(tr.sum()), np.zeros(tr.sum())])
        sc = StandardScaler().fit(X_tr)
        clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(X_tr), y_tr)
        p_pos = clf.predict_proba(sc.transform(feats_pos[te]))[:, 1]
        p_neg = clf.predict_proba(sc.transform(feats_neg[te]))[:, 1]
        dlist.extend([hd] * int(te.sum()))
        wins_arr = np.where(
            p_pos > p_neg + 1e-12,
            1.0,
            np.where(np.abs(p_pos - p_neg) <= 1e-12, 0.5, 0.0),
        )
        vlist.extend(wins_arr.tolist())
    return summarize_probe_slice_cluster(dlist, vlist)


def _extract_probes_for_doc(
    *,
    doc_id: str,
    items: np.ndarray,
    vocab: list[str],
    E_tfidf: np.ndarray,
    E_neu: np.ndarray,
    window: int,
    h_trace: int,
    h_ref: int,
    n_swaps_factor: int,
    seed: int,
    probes: list[tuple[int, int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    sem_valid_tfidf = np.linalg.norm(E_tfidf, axis=1) > 1e-12
    cached: list[dict[str, Any]] = []
    densities: list[float] = []
    swap_rates: list[float] = []
    edge_retentions: list[float] = []
    bfs_counts: dict[int, int] = {}

    for t, target_tok in probes:
        nodes, idx, W = build_cooccurrence_matrix(items, t, window, GAMMA)
        if target_tok not in idx:
            continue
        o, last = build_trace_vector(items, t, nodes, idx, h_trace, BETA)
        elig = eligible_mask(nodes, last, t, h_trace, h_ref)
        ia = idx[target_tok]
        if not elig[ia] or int(elig.sum()) < 20:
            continue
        n_nodes = len(nodes)
        densities.append(float(np.count_nonzero(W > 0) / max(1, n_nodes * (n_nodes - 1))))

        s_tfidf = _score_sem_centroid(E_tfidf, nodes, o)
        s_neu = _score_sem_centroid(E_neu, nodes, o)
        s_gp = score_mechanism_p(W, o, L=L_OP, lam=LAM_OP)
        s_ppr = score_ppr(W, o, alpha=ALPHA_PPR)
        s_recv = score_recv_norm_p(W, o, L=L_OP, lam=LAM_OP)
        s_rtau = score_recv_norm_tau(W, o, L=L_OP, lam=LAM_OP, tau_mult=1.0)

        s_rew_acc = np.zeros_like(s_gp)
        for _ in range(3):
            W_rew, acc_r, ret_r = _rewire_degree_weight_preserving(W, rng, n_swaps_factor=n_swaps_factor)
            swap_rates.append(acc_r)
            edge_retentions.append(ret_r)
            s_rew_acc += score_mechanism_p(W_rew, o, L=L_OP, lam=LAM_OP)
        s_rew = s_rew_acc / 3.0

        z_tfidf = _zscore_on_elig(s_tfidf, elig)
        z_neu = _zscore_on_elig(s_neu, elig)
        z_gp = _zscore_on_elig(s_gp, elig)
        z_rew = _zscore_on_elig(s_rew, elig)

        scorers = {
            "sem_tfidf": s_tfidf,
            "sem_minilm": s_neu,
            "graph_p": s_gp,
            "graph_ppr": s_ppr,
            "graph_recv": s_recv,
            "graph_recv_tau": s_rtau,
            "graph_rewired": s_rew,
            "hybrid_tfidf": 0.5 * z_tfidf + 0.5 * z_gp,
            "hybrid_tfidf_rewired": 0.5 * z_tfidf + 0.5 * z_rew,
            "hybrid_minilm": 0.5 * z_neu + 0.5 * z_gp,
            "hybrid_minilm_rewired": 0.5 * z_neu + 0.5 * z_rew,
        }

        bfs = bfs_distances_from_trace(W, o)
        for bval in bfs[elig]:
            iv = int(bval)
            bfs_counts[iv] = bfs_counts.get(iv, 0) + 1
        wp_full = walk_profile(W, o, L=MAX_L_MATCH)
        cnts = np.bincount(items[:t], minlength=len(vocab) + 1)
        d_vec = W.sum(axis=1)
        feats = np.column_stack([
            np.log1p([float(cnts[tok]) for tok in nodes]),
            np.log1p([float(t - last[tok]) for tok in nodes]),
            np.log1p([float(np.count_nonzero(W[i] > 0)) for i in range(n_nodes)]),
            np.log1p(d_vec),
            np.where(bfs >= 0, bfs.astype(float), 10.0),
        ])
        eidx = np.flatnonzero(elig)
        nidx = eidx[eidx != ia]
        if len(nidx) < 10:
            continue
        fz = (feats - feats[eidx].mean(0)) / np.where(feats[eidx].std(0) > 1e-9, feats[eidx].std(0), 1.0)
        rand_neg = int(rng.choice(nidx))

        coord_diff = np.max(np.abs(fz[nidx] - fz[ia]), axis=1)
        l2_5 = np.linalg.norm(fz[nidx] - fz[ia], axis=1)
        caliper_mask = (coord_diff <= CALIPER_5OBS_INF) & (bfs[nidx] == bfs[ia])
        caliper_ok = bool(np.any(caliper_mask))
        if caliper_ok:
            valid_pos = np.flatnonzero(caliper_mask)
            best_i = int(valid_pos[int(np.argmin(l2_5[valid_pos]))])
            matched_neg = int(nidx[best_i])
            wp_r = np.zeros_like(wp_full)
            for col_j in range(wp_full.shape[1]):
                wp_r[eidx, col_j] = rankdata(wp_full[eidx, col_j]) / (len(eidx) + 1.0)
            wp_z_full = (wp_r - wp_r[eidx].mean(0)) / np.where(
                wp_r[eidx].std(0) > 1e-12, wp_r[eidx].std(0), 1.0
            )
        else:
            valid_pos = np.array([], dtype=np.int64)
            matched_neg = int(nidx[int(np.argmin(l2_5))])
            wp_z_full = np.zeros_like(wp_full)

        cached.append({
            "doc": doc_id,
            "t": int(t),
            "target_tok": int(target_tok),
            "nodes": nodes,
            "ia": int(ia),
            "rand_neg": int(rand_neg),
            "matched_neg": int(matched_neg),
            "caliper_ok": caliper_ok,
            "valid_pos": valid_pos,
            "nidx": nidx,
            "fz": fz,
            "l2_5": l2_5,
            "feats": feats,
            "d_vec": d_vec,
            "wp_z_full": wp_z_full,
            "z_tfidf": z_tfidf,
            "z_neu": z_neu,
            "sem_valid_tfidf": sem_valid_tfidf,
            "raw_scores": scorers,
            "wins_unmatched": {k: _win(sc, ia, rand_neg) for k, sc in scorers.items()},
            "wins_5obs": {k: _win(sc, ia, matched_neg) for k, sc in scorers.items()},
        })

    diag = {
        "oov_tfidf_rate": float(np.mean(~sem_valid_tfidf)),
        "densities": densities,
        "swap_rates": swap_rates,
        "edge_retentions": edge_retentions,
        "bfs_counts": bfs_counts,
    }
    return cached, diag


def _evaluate_wp_spec(
    cached: list[dict[str, Any]],
    methods: list[str],
    *,
    wp_rank_caliper: float,
    wp_wt_caliper: float,
    wp_dist_caliper: float,
    l_match: int,
    compute_topo_log: bool = False,
    compute_dis_slices: bool = False,
    include_probe_records: bool = False,
) -> dict[str, Any]:
    matched_items = []
    probe_records = []
    for p in cached:
        ia = p["ia"]
        wp_ok = False
        wp_neg = p["matched_neg"]
        dz_by_hop = None
        if p["caliper_ok"]:
            valid_pos = p["valid_pos"]
            nidx = p["nidx"]
            fz = p["fz"]
            l2_5 = p["l2_5"]
            wp_z = p["wp_z_full"][:, :l_match]
            wp_coord = np.max(np.abs(wp_z[nidx[valid_pos]] - wp_z[ia]), axis=1)
            wt_diff = np.abs(fz[nidx[valid_pos], 3] - fz[ia, 3])
            dist_diff = np.abs(fz[nidx[valid_pos], 1] - fz[ia, 1])
            strict_mask = (
                (wp_coord <= wp_rank_caliper)
                & (wt_diff <= wp_wt_caliper)
                & (dist_diff <= wp_dist_caliper)
            )
            if np.any(strict_mask):
                wp_ok = True
                sub = valid_pos[strict_mask]
                l2_wp = np.linalg.norm(wp_z[nidx[sub]] - wp_z[ia], axis=1)
                l2_joint = np.sqrt(l2_5[sub] ** 2 + l2_wp ** 2)
                wp_neg = int(nidx[int(sub[int(np.argmin(l2_joint))])])
                dz_by_hop = [float(wp_z[ia, j] - wp_z[wp_neg, j]) for j in range(l_match)]

        wins_wp = {k: _win(p["raw_scores"][k], ia, wp_neg) for k in methods}
        both_invoc_tfidf = bool(p["sem_valid_tfidf"][p["target_tok"]] and p["sem_valid_tfidf"][p["nodes"][wp_neg]])
        sem_gap_tfidf = float(abs(p["z_tfidf"][ia] - p["z_tfidf"][wp_neg]))
        sem_gap_minilm = float(abs(p["z_neu"][ia] - p["z_neu"][wp_neg]))
        d_diff = float(p["d_vec"][ia] - p["d_vec"][wp_neg])

        if include_probe_records:
            probe_records.append({
                "doc": p["doc"],
                "t": p["t"],
                "caliper_ok": p["caliper_ok"],
                "wp_ok": wp_ok,
                "wins_unmatched": {k: p["wins_unmatched"][k] for k in methods},
                "wins_5obs": {k: p["wins_5obs"][k] for k in methods},
                "wins_wp": wins_wp,
            })

        if wp_ok:
            matched_items.append({
                "doc": p["doc"],
                "feat_pos": p["feats"][ia],
                "feat_neg": p["feats"][wp_neg],
                "feat_rand": p["feats"][p["rand_neg"]],
                "wp_pos": p["wp_z_full"][ia, :l_match],
                "wp_neg": p["wp_z_full"][wp_neg, :l_match],
                "dz_by_hop": dz_by_hop,
                "d_diff": d_diff,
                "both_invoc_tfidf": both_invoc_tfidf,
                "sem_gap_tfidf": sem_gap_tfidf,
                "sem_gap_minilm": sem_gap_minilm,
                "wins": wins_wp,
            })

    n_tot = len(cached)
    n_wp = len(matched_items)
    docs_wp = [m["doc"] for m in matched_items]

    if n_wp > 0:
        Xp = np.array([m["feat_pos"] for m in matched_items])
        Xn = np.array([m["feat_neg"] for m in matched_items])
        Xr = np.array([m["feat_rand"] for m in matched_items])
        smd_5 = {fn: _smd(Xp[:, i], Xn[:, i]) for i, fn in enumerate(FNAMES)}
        Wp_p = np.array([m["wp_pos"] for m in matched_items])
        Wp_n = np.array([m["wp_neg"] for m in matched_items])
        smd_wp = {f"hop_{j+1}": _smd(Wp_p[:, j], Wp_n[:, j]) for j in range(l_match)}
        dz_mat = np.array([m["dz_by_hop"] for m in matched_items])
        mean_dz_by_hop = {f"hop_{j+1}": float(np.mean(dz_mat[:, j])) for j in range(l_match)}
        mean_dz_overall = float(np.mean(dz_mat))
        d_diffs = np.array([m["d_diff"] for m in matched_items], dtype=np.float64)
        mean_d_diff = float(np.mean(d_diffs))
        se_d_diff = float(np.std(d_diffs, ddof=1) / np.sqrt(n_wp)) if n_wp > 1 else 0.0
        method_stats = {
            k: summarize_probe_slice_cluster(docs_wp, [m["wins"][k] for m in matched_items])
            for k in methods
        }
        topo_res = _eval_topo_logistic_cluster(docs_wp, Xp, Xn, Xr) if compute_topo_log else None
    else:
        smd_5, smd_wp, mean_dz_by_hop, mean_dz_overall = {}, {}, {}, None
        mean_d_diff, se_d_diff, method_stats, topo_res = None, None, {}, None

    out: dict[str, Any] = {
        "matching_params": {
            "caliper_5obs_inf": CALIPER_5OBS_INF,
            "exact_bfs": True,
            "wp_rank_caliper": wp_rank_caliper,
            "wp_wt_caliper": wp_wt_caliper,
            "wp_dist_caliper": wp_dist_caliper,
            "l_match": l_match,
        },
        "operator_params_fixed": {
            "L_op": L_OP,
            "lam_op": LAM_OP,
            "ppr_alpha": ALPHA_PPR,
        },
        "n_total": n_tot,
        "n_wp": n_wp,
        "retention": n_wp / max(1, n_tot),
        "g_eff": len(set(docs_wp)),
        "max_smd_5obs": float(max(smd_5.values())) if smd_5 else None,
        "smd_5obs": smd_5,
        "max_smd_wp": float(max(smd_wp.values())) if smd_wp else None,
        "smd_wp": smd_wp,
        "mean_delta_z_wp": mean_dz_overall,
        "mean_delta_z_wp_by_hop": mean_dz_by_hop,
        "mean_d_diff": mean_d_diff,
        "se_d_diff": se_d_diff,
        "methods": method_stats,
    }
    if compute_topo_log:
        out["topo_log"] = topo_res

    if compute_dis_slices:
        dis_tf = [m for m in matched_items if m["both_invoc_tfidf"] and m["sem_gap_tfidf"] <= 0.25]
        dis_ml = [m for m in matched_items if m["sem_gap_minilm"] <= 0.25]
        for tag, sub in (("dis_wp_tfidf_invoc", dis_tf), ("dis_wp_minilm", dis_ml)):
            if sub:
                Xp_d = np.array([m["feat_pos"] for m in sub])
                Xn_d = np.array([m["feat_neg"] for m in sub])
                smds_d = {fn: _smd(Xp_d[:, i], Xn_d[:, i]) for i, fn in enumerate(FNAMES)}
                docs_d = [m["doc"] for m in sub]
                out[tag] = {
                    "n": len(sub),
                    "g_eff": len(set(docs_d)),
                    "max_smd_5obs": float(max(smds_d.values())),
                    "smd_5obs": smds_d,
                    "methods": {
                        k: summarize_probe_slice_cluster(docs_d, [m["wins"][k] for m in sub])
                        for k in methods
                    },
                }
            else:
                out[tag] = {"n": 0, "g_eff": 0, "methods": {}}

    if include_probe_records:
        out["_probe_records"] = probe_records
    return out


def _summarize_base_stage(
    cached: list[dict[str, Any]],
    methods: list[str],
    stage: str,
) -> dict[str, Any]:
    if stage == "unmatched":
        sub = cached
        neg_key, win_key = "rand_neg", "wins_unmatched"
        do_topo = True
    elif stage == "matched_5obs":
        sub = [p for p in cached if p["caliper_ok"]]
        neg_key, win_key = "matched_neg", "wins_5obs"
        do_topo = True
    elif stage == "dis_5obs_tfidf_invoc":
        sub = [
            p for p in cached
            if p["caliper_ok"]
            and p["sem_valid_tfidf"][p["target_tok"]]
            and p["sem_valid_tfidf"][p["nodes"][p["matched_neg"]]]
            and abs(p["z_tfidf"][p["ia"]] - p["z_tfidf"][p["matched_neg"]]) <= 0.25
        ]
        neg_key, win_key = "matched_neg", "wins_5obs"
        do_topo = False
    elif stage == "dis_5obs_minilm":
        sub = [
            p for p in cached
            if p["caliper_ok"]
            and abs(p["z_neu"][p["ia"]] - p["z_neu"][p["matched_neg"]]) <= 0.25
        ]
        neg_key, win_key = "matched_neg", "wins_5obs"
        do_topo = False
    else:
        raise ValueError(stage)

    docs = [p["doc"] for p in sub]
    Xp = np.array([p["feats"][p["ia"]] for p in sub])
    Xn = np.array([p["feats"][p[neg_key]] for p in sub])
    Xr = np.array([p["feats"][p["rand_neg"]] for p in sub])
    smds = {fn: _smd(Xp[:, i], Xn[:, i]) for i, fn in enumerate(FNAMES)} if sub else {}
    res: dict[str, Any] = {
        "n": len(sub),
        "retention": len(sub) / max(1, len(cached)),
        "g_eff": len(set(docs)),
        "max_smd_5obs": float(max(smds.values())) if smds else None,
        "smd_5obs": smds,
        "methods": {
            k: summarize_probe_slice_cluster(docs, [p[win_key][k] for p in sub])
            for k in methods
        },
    }
    if do_topo:
        res["topo_log"] = _eval_topo_logistic_cluster(docs, Xp, Xn, Xr)
    return res


def run_locomo_with_replacement_mean_balanced_wp(
    cached: list[dict[str, Any]],
    methods: list[str],
    *,
    wp_rank_caliper: float = 0.50,
    wp_wt_caliper: float = 0.25,
    wp_dist_caliper: float = 0.35,
    l_match: int = 3,
) -> dict[str, Any]:
    """Strictly win-credit-blind, with-replacement per-probe Lagrangian tilting +
    coordinate swaps on dynamic prefix graphs G_t for closed-vocabulary LoCoMo-10.

    NEVER accesses any retrieval score or win outcome during negative selection!
    """
    probe_cands: list[dict[str, Any]] = []
    for p in cached:
        if not p["caliper_ok"]:
            continue
        ia = p["ia"]
        valid_pos = p["valid_pos"]
        nidx = p["nidx"]
        fz = p["fz"]
        l2_5 = p["l2_5"]
        wp_z = p["wp_z_full"][:, :l_match]
        wp_coord = np.max(np.abs(wp_z[nidx[valid_pos]] - wp_z[ia]), axis=1)
        wt_diff = np.abs(fz[nidx[valid_pos], 3] - fz[ia, 3])
        dist_diff = np.abs(fz[nidx[valid_pos], 1] - fz[ia, 1])
        strict_mask = (
            (wp_coord <= wp_rank_caliper)
            & (wt_diff <= wp_wt_caliper)
            & (dist_diff <= wp_dist_caliper)
        )
        if not np.any(strict_mask):
            continue
        sub = valid_pos[strict_mask]
        feas_negs = nidx[sub]
        l2_wp = np.linalg.norm(wp_z[feas_negs] - wp_z[ia], axis=1)
        l2_joint = np.sqrt(l2_5[sub] ** 2 + l2_wp ** 2)
        dz_vec = wp_z[ia] - wp_z[feas_negs]
        delta_mean = np.mean(dz_vec, axis=1)

        # Greedy baseline (mu=0) index inside feasible list
        greedy_k = int(np.argmin(l2_joint))
        probe_cands.append({
            "probe": p,
            "feas_negs": feas_negs,
            "l2_joint": l2_joint,
            "delta_mean": delta_mean,
            "dz_vec": dz_vec,
            "greedy_k": greedy_k,
        })

    n_wp = len(probe_cands)
    n_feas_arr = np.array([len(c["feas_negs"]) for c in probe_cands], dtype=np.int64)
    n_singleton = int(np.sum(n_feas_arr == 1))
    frac_singleton = float(n_singleton / max(1, n_wp))

    # Group by conversation (with-replacement per-probe selection within each dialogue)
    by_conv: dict[str, list[int]] = {}
    for idx_c, c in enumerate(probe_cands):
        by_conv.setdefault(c["probe"]["doc"], []).append(idx_c)

    selected_k = [c["greedy_k"] for c in probe_cands]
    conv_diagnostics: dict[str, Any] = {}

    for cid, idxs in sorted(by_conv.items()):
        def _conv_mean_dz(mu: float) -> tuple[list[int], float]:
            ks: list[int] = []
            dzs: list[float] = []
            for ii in idxs:
                rec = probe_cands[ii]
                costs = rec["l2_joint"] + mu * rec["delta_mean"]
                k_best = int(np.argmin(costs))
                ks.append(k_best)
                dzs.append(float(rec["delta_mean"][k_best]))
            return ks, float(np.mean(dzs))

        ks0, mean0 = _conv_mean_dz(0.0)
        best_ks, best_mean, best_mu = ks0, mean0, 0.0

        # Grid + bisection over scalar Lagrangian tilt mu (purely on covariate delta_mean)
        lo, hi = -25.0, 25.0
        ks_lo, m_lo = _conv_mean_dz(lo)
        ks_hi, m_hi = _conv_mean_dz(hi)
        for cand_ks, cand_m, cand_mu in ((ks_lo, m_lo, lo), (ks_hi, m_hi, hi)):
            if abs(cand_m) < abs(best_mean):
                best_ks, best_mean, best_mu = cand_ks, cand_m, cand_mu

        for _ in range(30):
            mid = 0.5 * (lo + hi)
            ks_m, m_m = _conv_mean_dz(mid)
            if abs(m_m) < abs(best_mean):
                best_ks, best_mean, best_mu = ks_m, m_m, mid
            if m_m > 0.0:
                lo = mid
            else:
                hi = mid

        # Coordinate refinement over probes with n_feas >= 2 to tighten |conv_mean_dz|
        cur_ks = list(best_ks)
        cur_sum = sum(float(probe_cands[idxs[pos]]["delta_mean"][cur_ks[pos]]) for pos in range(len(idxs)))
        m_cnt = len(idxs)
        for _ in range(200):
            cur_mean = cur_sum / m_cnt
            best_move = None
            best_new_abs = abs(cur_mean)
            best_pen = float("inf")
            for pos, ii in enumerate(idxs):
                rec = probe_cands[ii]
                if len(rec["feas_negs"]) < 2:
                    continue
                k_cur = cur_ks[pos]
                d_cur = float(rec["delta_mean"][k_cur])
                l_cur = float(rec["l2_joint"][k_cur])
                for k_alt in range(len(rec["feas_negs"])):
                    if k_alt == k_cur:
                        continue
                    new_sum = cur_sum - d_cur + float(rec["delta_mean"][k_alt])
                    new_abs = abs(new_sum / m_cnt)
                    pen = float(rec["l2_joint"][k_alt]) - l_cur
                    if new_abs < best_new_abs - 1e-9 or (
                        abs(new_abs - best_new_abs) <= 1e-9 and pen < best_pen - 1e-9
                    ):
                        best_new_abs = new_abs
                        best_pen = pen
                        best_move = (pos, k_alt, new_sum)
            if best_move is None or best_new_abs >= abs(cur_mean) - 1e-9:
                break
            pos, k_alt, new_sum = best_move
            cur_ks[pos] = k_alt
            cur_sum = new_sum

        for pos, ii in enumerate(idxs):
            selected_k[ii] = cur_ks[pos]

        n_flex = sum(1 for ii in idxs if len(probe_cands[ii]["feas_negs"]) >= 2)
        conv_diagnostics[cid] = {
            "n_wp": len(idxs),
            "n_singleton_locked": len(idxs) - n_flex,
            "n_flexible_ge2": n_flex,
            "greedy_mean_delta_z_wp": float(mean0),
            "balanced_mean_delta_z_wp": float(cur_sum / m_cnt),
            "optimal_mu": float(best_mu),
        }

    def _summarize_selection(indices: list[int], tag: str) -> dict[str, Any]:
        docs = [probe_cands[i]["probe"]["doc"] for i in indices]
        Xp = np.array([probe_cands[i]["probe"]["feats"][probe_cands[i]["probe"]["ia"]] for i in indices])
        neg_nodes = [int(probe_cands[i]["feas_negs"][selected_k[i]]) for i in indices]
        Xn = np.array([probe_cands[i]["probe"]["feats"][neg] for i, neg in zip(indices, neg_nodes)])
        Xr = np.array([probe_cands[i]["probe"]["feats"][probe_cands[i]["probe"]["rand_neg"]] for i in indices])
        smd5 = {fn: _smd(Xp[:, j], Xn[:, j]) for j, fn in enumerate(FNAMES)}
        dzs = np.array([probe_cands[i]["delta_mean"][selected_k[i]] for i in indices], dtype=np.float64)
        dz_greedy = np.array([probe_cands[i]["delta_mean"][probe_cands[i]["greedy_k"]] for i in indices], dtype=np.float64)
        dz_hops = np.array([probe_cands[i]["dz_vec"][selected_k[i]] for i in indices], dtype=np.float64)
        m_stats = {
            mk: summarize_probe_slice_cluster(
                docs,
                [
                    _win(probe_cands[i]["probe"]["raw_scores"][mk], probe_cands[i]["probe"]["ia"], neg)
                    for i, neg in zip(indices, neg_nodes)
                ],
            )
            for mk in methods
        }
        return {
            "subset_tag": tag,
            "n": len(indices),
            "g_eff": len(set(docs)),
            "max_smd_5obs": float(max(smd5.values())),
            "smd_5obs": smd5,
            "greedy_mean_delta_z_wp": float(np.mean(dz_greedy)),
            "mean_delta_z_wp": float(np.mean(dzs)),
            "mean_delta_z_wp_by_hop": {f"hop_{j+1}": float(np.mean(dz_hops[:, j])) for j in range(l_match)},
            "frac_positive_skew": float(np.mean(dzs > 1e-12)),
            "topo_log": _eval_topo_logistic_cluster(docs, Xp, Xn, Xr),
            "methods": m_stats,
        }

    all_idx = list(range(n_wp))
    flex_idx = [i for i in range(n_wp) if len(probe_cands[i]["feas_negs"]) >= 2]
    full_res = _summarize_selection(all_idx, "all_wp_probes_with_replacement")
    flex_res = _summarize_selection(flex_idx, "flexible_n_feas_ge_2_only")

    return {
        "n_total_probes": len(cached),
        "n_wp": n_wp,
        "retention": n_wp / max(1, len(cached)),
        "pool_diagnostics": {
            "n_singleton_locked": n_singleton,
            "frac_singleton_locked": frac_singleton,
            "n_flexible_ge2": len(flex_idx),
            "median_n_feas": float(np.median(n_feas_arr)),
            "mean_n_feas": float(np.mean(n_feas_arr)),
            "iqr_n_feas": [float(np.percentile(n_feas_arr, 25)), float(np.percentile(n_feas_arr, 75))],
            "max_n_feas": int(np.max(n_feas_arr)),
        },
        "per_conversation_diagnostics": conv_diagnostics,
        "full_with_replacement": full_res,
        "flexible_ge2_subset": flex_res,
    }


def _apply_slice_and_family_multiplicity(
    slice_dict: dict[str, dict[str, Any]],
    methods_in_family: list[str],
    family_name: str,
) -> dict[str, Any]:
    global_coords: list[tuple[str, str]] = []
    global_p_flip: list[float] = []
    global_p_t: list[float] = []

    for sname, sdata in slice_dict.items():
        m_dict = sdata["methods"]
        present = [m for m in methods_in_family if m in m_dict and m_dict[m].get("n", 0) > 0]
        if not present:
            continue
        ps_flip = [float(m_dict[m]["primary_signflip_H0_sym"]["p_two_sided"]) for m in present]
        ps_t = [
            float(m_dict[m]["robustness_cluster_t_H0_mean"]["p_two_sided"])
            if m_dict[m]["robustness_cluster_t_H0_mean"]["p_two_sided"] is not None
            else float("nan")
            for m in present
        ]
        h_flip = holm(ps_flip)
        h_t = holm(ps_t)
        for m, hf, ht, pf, pt in zip(present, h_flip, h_t, ps_flip, ps_t):
            m_dict[m].setdefault("multiplicity", {})[family_name] = {
                "within_slice_m": len(present),
                "within_slice_holm_signflip": float(hf),
                "within_slice_holm_cluster_t": float(ht) if np.isfinite(ht) else None,
            }
            global_coords.append((sname, m))
            global_p_flip.append(pf)
            global_p_t.append(pt)

    q_flip = benjamini_hochberg(global_p_flip)
    q_t = benjamini_hochberg(global_p_t)
    h_glob_flip = holm(global_p_flip)
    for (sname, m), qf, qt, hgf in zip(global_coords, q_flip, q_t, h_glob_flip):
        entry = slice_dict[sname]["methods"][m]["multiplicity"][family_name]
        entry["global_family_m"] = len(global_coords)
        entry["global_bh_q_signflip"] = float(qf)
        entry["global_bh_q_cluster_t"] = float(qt) if np.isfinite(qt) else None
        entry["global_holm_p_signflip"] = float(hgf)

    return {
        "family_name": family_name,
        "total_tests_m": len(global_coords),
        "slices_included": list(slice_dict.keys()),
        "methods_included": methods_in_family,
    }


def main() -> None:
    _install_offline_guard()
    t0 = time.perf_counter()

    data_dir = ROOT / "code" / "ivrc_r9" / "data"
    out_dir = ROOT / "Neurocomputing" / "results" / "exp3_g38"
    out_dir.mkdir(parents=True, exist_ok=True)

    man_path = data_dir / "gutenberg_extended" / "corpus_manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    cache_npz = data_dir / "minilm_vocab_cache_g38.npz"
    exp_npz_sha = manifest["minilm_cache_g38"]["sha256"]
    act_npz_sha = hashlib.sha256(cache_npz.read_bytes()).hexdigest().lower()
    if act_npz_sha != exp_npz_sha:
        raise RuntimeError(f"MiniLM G38 cache SHA-256 mismatch: {act_npz_sha} != {exp_npz_sha}")

    emb_lookup, emb_meta = load_cached_embeddings(cache_npz)
    print(f"Loaded offline MiniLM G38 cache: {len(emb_lookup)} words, sha256={act_npz_sha[:16]}...")

    all_44_tokens, book_shas = load_extended_gutenberg_tokens(data_dir)
    per_book_ctx = _precompute_book_contexts(all_44_tokens, ctx_win=10, max_scan=15000)

    all_methods = [
        "sem_tfidf", "sem_minilm", "graph_p", "graph_ppr",
        "graph_recv", "graph_recv_tau", "graph_rewired",
        "hybrid_tfidf", "hybrid_tfidf_rewired", "hybrid_minilm", "hybrid_minilm_rewired",
    ]
    gut_tfidf_methods = [
        "sem_tfidf", "graph_p", "graph_ppr", "graph_recv",
        "graph_recv_tau", "graph_rewired", "hybrid_tfidf", "hybrid_tfidf_rewired",
    ]
    gut_minilm_methods = [
        "sem_minilm", "graph_p", "graph_ppr", "graph_recv",
        "graph_recv_tau", "graph_rewired", "hybrid_minilm", "hybrid_minilm_rewired",
    ]
    locomo_methods = [
        "sem_tfidf", "sem_minilm", "graph_p", "graph_ppr",
        "graph_recv", "graph_recv_tau", "graph_rewired",
        "hybrid_tfidf", "hybrid_minilm", "hybrid_minilm_rewired",
    ]

    cached_by_dataset: dict[str, list[dict[str, Any]]] = {}
    regime_meta: dict[str, Any] = {}

    regime_cfgs = [
        ("gutenberg_a", None, 50, 10, 50, 20, 5000, 1800, 220, 10, 41000),
        ("gutenberg_b", 0.35, 50, 10, 50, 20, 5000, 1800, 220, 10, 31000),
        ("gutenberg_c", None, 15, 4, 15, 15, 12000, 3000, 400, 8, 51000),
    ]

    for rkey, mgf, mga, win, ht, hr, vpl, msl, vs, nsf, sbase in regime_cfgs:
        tr = time.perf_counter()
        recs_all: list[dict[str, Any]] = []
        oov_rates: list[float] = []
        densities: list[float] = []
        swap_rates: list[float] = []
        edge_retentions: list[float] = []
        bfs_counts: dict[int, int] = {}
        excluded_books: list[dict[str, Any]] = []

        for book_idx, fid in enumerate(EXTENDED_CORPUS_FILES):
            toks = all_44_tokens[fid]
            items, vocab, raw_pos, cut_vocab = _extract_prefix_vocab_stream(
                toks, vocab_prefix_len=vpl, max_stream_len=msl, vocab_size=vs
            )
            T = len(items)
            if T < 600:
                excluded_books.append({"book": fid, "reason": "short_stream", "T": T})
                continue
            gap_cut = int(mgf * T) if mgf is not None else mga
            cand_probes = []
            last_seen: dict[int, int] = {}
            for t in range(T):
                tok = int(items[t])
                if t >= int(0.70 * T) and int(raw_pos[t]) >= cut_vocab and tok in last_seen and (t - last_seen[tok]) >= gap_cut:
                    cand_probes.append((t, tok))
                last_seen[tok] = t
            if not cand_probes:
                excluded_books.append({
                    "book": fid,
                    "reason": "zero_post_cutoff_probes",
                    "T": T,
                    "max_raw_pos": int(raw_pos[-1]) if len(raw_pos) else 0,
                    "cut_vocab": cut_vocab,
                })
                continue
            probes = cand_probes[::max(1, len(cand_probes) // 30)][:30]
            assert all(int(raw_pos[t]) >= cut_vocab for t, _ in probes), f"Future leakage in {fid}"

            E_tfidf = _build_out_of_book_embeddings_fast(per_book_ctx, fid, vocab, dim=32)
            E_neu = _embed_matrix_for_vocab(vocab, emb_lookup)
            assert np.all(np.linalg.norm(E_neu, axis=1) > 0.99), f"OOV in MiniLM G38 for {fid}"

            doc_recs, diag = _extract_probes_for_doc(
                doc_id=fid,
                items=items,
                vocab=vocab,
                E_tfidf=E_tfidf,
                E_neu=E_neu,
                window=win,
                h_trace=ht,
                h_ref=hr,
                n_swaps_factor=nsf,
                seed=sbase + book_idx,
                probes=probes,
            )
            recs_all.extend(doc_recs)
            oov_rates.append(diag["oov_tfidf_rate"])
            densities.extend(diag["densities"])
            swap_rates.extend(diag["swap_rates"])
            edge_retentions.extend(diag["edge_retentions"])
            for bk, bv in diag["bfs_counts"].items():
                bfs_counts[bk] = bfs_counts.get(bk, 0) + bv

        cached_by_dataset[rkey] = recs_all
        tot_bfs = max(1, sum(bfs_counts.values()))
        g_eff = len(set(r["doc"] for r in recs_all))
        assert g_eff >= 30, f"Regime {rkey} has G_eff={g_eff} < 30!"
        regime_meta[rkey] = {
            "g_evaluated": g_eff,
            "excluded_books": excluded_books,
            "mean_oov_tfidf_rate": float(np.mean(oov_rates)),
            "mean_oov_minilm_rate": 0.0,
            "mean_graph_density": float(np.mean(densities)),
            "eligible_bfs_frac": {str(k): float(v / tot_bfs) for k, v in sorted(bfs_counts.items())},
            "rewiring_diagnostics": {
                "n_swaps_factor": nsf,
                "mean_swap_accept_rate": float(np.mean(swap_rates)),
                "mean_edge_retention_frac": float(np.mean(edge_retentions)),
                "mean_edge_broken_frac": float(1.0 - np.mean(edge_retentions)),
            },
        }
        print(
            f"  {rkey}: n={len(recs_all)}, G={g_eff}, excluded={len(excluded_books)}, "
            f"dens={regime_meta[rkey]['mean_graph_density']:.3f}, "
            f"bfs2={100*regime_meta[rkey]['eligible_bfs_frac'].get('2', 0.0):.2f}%, "
            f"rew_broken={100*regime_meta[rkey]['rewiring_diagnostics']['mean_edge_broken_frac']:.1f}%, "
            f"elapsed={time.perf_counter()-tr:.2f}s"
        )

    # LoCoMo-10 (unchanged 10 conversations, 350 probes)
    tl = time.perf_counter()
    locomo_json = data_dir / "locomo10.json"
    convs, locomo_sha_prefix = load_locomo_conversations(locomo_json)
    locomo_recs: list[dict[str, Any]] = []
    loc_oov, loc_dens, loc_swap, loc_ret = [], [], [], []
    loc_bfs: dict[int, int] = {}
    for c_idx, c in enumerate(convs):
        sid = c["sample_id"]
        items, vocab, raw_pos, kept_sess, cut_vocab = _extract_locomo_prefix_stream(
            c["tokens"], c["session_ids"], vocab_size=260, min_count=2, skip_top=5
        )
        T = len(items)
        if T < 400:
            continue
        E_tfidf = _build_locomo_ooc_tfidf(convs, sid, vocab, dim=32)
        E_neu = _embed_matrix_for_vocab(vocab, emb_lookup)
        assert np.all(np.linalg.norm(E_neu, axis=1) > 0.99), f"OOV in LoCoMo MiniLM for {sid}"
        cand_probes = []
        last_seen_l: dict[int, int] = {}
        last_sess_l: dict[int, int] = {}
        for t in range(T):
            tok = int(items[t])
            cur_s = int(kept_sess[t])
            if (
                t >= int(0.55 * T)
                and int(raw_pos[t]) >= cut_vocab
                and tok in last_seen_l
                and (t - last_seen_l[tok]) >= 15
                and (cur_s - last_sess_l[tok]) >= 1
            ):
                cand_probes.append((t, tok))
            last_seen_l[tok] = t
            last_sess_l[tok] = cur_s
        probes = cand_probes[::max(1, len(cand_probes) // 35)][:35]
        assert all(int(raw_pos[t]) >= cut_vocab for t, _ in probes)
        doc_recs, diag = _extract_probes_for_doc(
            doc_id=sid,
            items=items,
            vocab=vocab,
            E_tfidf=E_tfidf,
            E_neu=E_neu,
            window=4,
            h_trace=15,
            h_ref=15,
            n_swaps_factor=8,
            seed=61000 + c_idx,
            probes=probes,
        )
        locomo_recs.extend(doc_recs)
        loc_oov.append(diag["oov_tfidf_rate"])
        loc_dens.extend(diag["densities"])
        loc_swap.extend(diag["swap_rates"])
        loc_ret.extend(diag["edge_retentions"])
        for bk, bv in diag["bfs_counts"].items():
            loc_bfs[bk] = loc_bfs.get(bk, 0) + bv
    cached_by_dataset["locomo10"] = locomo_recs
    tot_lbfs = max(1, sum(loc_bfs.values()))
    regime_meta["locomo10"] = {
        "g_evaluated": len(set(r["doc"] for r in locomo_recs)),
        "locomo_sha256_prefix": locomo_sha_prefix,
        "mean_oov_tfidf_rate": float(np.mean(loc_oov)),
        "mean_oov_minilm_rate": 0.0,
        "mean_graph_density": float(np.mean(loc_dens)),
        "eligible_bfs_frac": {str(k): float(v / tot_lbfs) for k, v in sorted(loc_bfs.items())},
        "rewiring_diagnostics": {
            "n_swaps_factor": 8,
            "mean_swap_accept_rate": float(np.mean(loc_swap)),
            "mean_edge_retention_frac": float(np.mean(loc_ret)),
            "mean_edge_broken_frac": float(1.0 - np.mean(loc_ret)),
        },
    }
    print(f"  locomo10: n={len(locomo_recs)}, G={regime_meta['locomo10']['g_evaluated']}, elapsed={time.perf_counter()-tl:.2f}s")

    # 2. Baseline evaluations
    baseline_results: dict[str, Any] = {}
    probe_level_export: dict[str, list[dict[str, Any]]] = {}

    for dkey in ("gutenberg_a", "gutenberg_b", "gutenberg_c", "locomo10"):
        cached = cached_by_dataset[dkey]
        wp_base = _evaluate_wp_spec(
            cached, all_methods,
            wp_rank_caliper=0.50, wp_wt_caliper=0.25, wp_dist_caliper=0.35, l_match=3,
            compute_topo_log=True, compute_dis_slices=True, include_probe_records=True,
        )
        probe_level_export[dkey] = wp_base.pop("_probe_records")

        entry = {
            "unmatched": _summarize_base_stage(cached, all_methods, "unmatched"),
            "matched_5obs": _summarize_base_stage(cached, all_methods, "matched_5obs"),
            "matched_wp_050_L3": wp_base,
            "dis_5obs_tfidf_invoc": _summarize_base_stage(cached, all_methods, "dis_5obs_tfidf_invoc"),
            "dis_5obs_minilm": _summarize_base_stage(cached, all_methods, "dis_5obs_minilm"),
            "dis_wp_tfidf_invoc": wp_base.pop("dis_wp_tfidf_invoc"),
            "dis_wp_minilm": wp_base.pop("dis_wp_minilm"),
        }
        if dkey == "locomo10":
            entry["matched_wp_015_L3"] = _evaluate_wp_spec(
                cached, all_methods,
                wp_rank_caliper=0.15, wp_wt_caliper=0.25, wp_dist_caliper=0.35, l_match=3,
                compute_topo_log=True, compute_dis_slices=False, include_probe_records=False,
            )
        baseline_results[dkey] = entry

    # Exp 3 Closed-Vocab LoCoMo-10 Per-Probe With-Replacement Mean-Balanced WP*
    locomo_mb = run_locomo_with_replacement_mean_balanced_wp(
        cached_by_dataset["locomo10"], locomo_methods
    )
    print(
        f"  LoCoMo Mean-Balanced WP* (with-replacement): n_wp={locomo_mb['n_wp']}, "
        f"singletons={locomo_mb['pool_diagnostics']['n_singleton_locked']} "
        f"({100*locomo_mb['pool_diagnostics']['frac_singleton_locked']:.1f}%), "
        f"DzWP {locomo_mb['full_with_replacement']['greedy_mean_delta_z_wp']:+.4f} -> "
        f"{locomo_mb['full_with_replacement']['mean_delta_z_wp']:+.4f}, "
        f"Graph-P={locomo_mb['full_with_replacement']['methods']['graph_p']['win_rate_pooled']:.3f}"
    )

    # 3. Confirmatory multiplicity adjustment
    t5_slices = {
        f"{dk}_{st}": baseline_results[dk][st]
        for dk in ("gutenberg_a", "gutenberg_b", "gutenberg_c")
        for st in ("unmatched", "matched_5obs", "matched_wp_050_L3", "dis_5obs_tfidf_invoc")
    }
    fam_t5 = _apply_slice_and_family_multiplicity(t5_slices, gut_tfidf_methods, "table5_gutenberg_tfidf_primary")

    t5_matched_slices = {
        f"{dk}_{st}": baseline_results[dk][st]
        for dk in ("gutenberg_a", "gutenberg_b", "gutenberg_c")
        for st in ("matched_5obs", "matched_wp_050_L3", "dis_5obs_tfidf_invoc", "dis_wp_tfidf_invoc")
    }
    fam_t5_matched = _apply_slice_and_family_multiplicity(t5_matched_slices, gut_tfidf_methods, "table5_matched_and_dis")

    t6_gut_slices = {
        f"{dk}_{st}": baseline_results[dk][st]
        for dk in ("gutenberg_a", "gutenberg_b", "gutenberg_c")
        for st in ("matched_5obs", "matched_wp_050_L3", "dis_5obs_minilm", "dis_wp_minilm")
    }
    fam_t6_gut = _apply_slice_and_family_multiplicity(t6_gut_slices, gut_minilm_methods, "table6_gutenberg_minilm")

    t6_loc_slices = {
        f"locomo10_{st}": baseline_results["locomo10"][st]
        for st in ("unmatched", "matched_5obs", "matched_wp_050_L3", "matched_wp_015_L3", "dis_5obs_minilm", "dis_wp_minilm")
    }
    t6_loc_slices["locomo10_matched_wp_050_mean_balanced"] = locomo_mb["full_with_replacement"]
    fam_t6_loc = _apply_slice_and_family_multiplicity(t6_loc_slices, locomo_methods, "table6_locomo10")

    # 4. Exploratory WP* Sensitivity Sweeps (15 settings x 4 datasets)
    print("\nRunning 15-setting WP* Sensitivity Sweeps...")
    ts = time.perf_counter()
    wp_rank_grid = (0.15, 0.25, 0.35, 0.50, 0.75, 1.00)
    l_match_grid = (2, 3, 5, 8)
    wp_wt_grid = (0.10, 0.25, 0.50)
    wp_dist_grid = (0.20, 0.35, 0.45)

    sensitivity_specs: list[tuple[str, dict[str, Any]]] = []
    for r_cal in wp_rank_grid:
        sensitivity_specs.append((
            f"rank_{r_cal:.2f}_wt0.25_dist0.35_L3",
            {"axis": "wp_rank_caliper", "wp_rank_caliper": r_cal, "wp_wt_caliper": 0.25, "wp_dist_caliper": 0.35, "l_match": 3, "topo": True},
        ))
    for lm in l_match_grid:
        if lm == 3:
            continue
        sensitivity_specs.append((
            f"Lmatch_{lm}_rank0.50_wt0.25_dist0.35",
            {"axis": "l_match_truncation_at_rank050", "wp_rank_caliper": 0.50, "wp_wt_caliper": 0.25, "wp_dist_caliper": 0.35, "l_match": lm, "topo": False},
        ))
    for lm in (5, 8):
        sensitivity_specs.append((
            f"Lmatch_{lm}_rank0.25_wt0.25_dist0.35",
            {"axis": "l_match_truncation_at_rank025", "wp_rank_caliper": 0.25, "wp_wt_caliper": 0.25, "wp_dist_caliper": 0.35, "l_match": lm, "topo": False},
        ))
    for w_cal in wp_wt_grid:
        if abs(w_cal - 0.25) < 1e-9:
            continue
        sensitivity_specs.append((
            f"wt_{w_cal:.2f}_rank0.50_dist0.35_L3",
            {"axis": "wp_wt_caliper", "wp_rank_caliper": 0.50, "wp_wt_caliper": w_cal, "wp_dist_caliper": 0.35, "l_match": 3, "topo": False},
        ))
    for d_cal in wp_dist_grid:
        if abs(d_cal - 0.35) < 1e-9:
            continue
        sensitivity_specs.append((
            f"dist_{d_cal:.2f}_rank0.50_wt0.25_L3",
            {"axis": "wp_dist_caliper", "wp_rank_caliper": 0.50, "wp_wt_caliper": 0.25, "wp_dist_caliper": d_cal, "l_match": 3, "topo": False},
        ))

    sensitivity_results: dict[str, dict[str, Any]] = {}
    exploratory_flat_slices: dict[str, dict[str, Any]] = {}
    core_graph_and_sem = [
        "sem_tfidf", "sem_minilm", "graph_p", "graph_ppr",
        "graph_recv", "graph_recv_tau", "graph_rewired", "hybrid_tfidf", "hybrid_minilm",
    ]
    for dkey in ("gutenberg_a", "gutenberg_b", "gutenberg_c", "locomo10"):
        cached = cached_by_dataset[dkey]
        sensitivity_results[dkey] = {}
        for tag, cfg in sensitivity_specs:
            res_s = _evaluate_wp_spec(
                cached, all_methods,
                wp_rank_caliper=cfg["wp_rank_caliper"],
                wp_wt_caliper=cfg["wp_wt_caliper"],
                wp_dist_caliper=cfg["wp_dist_caliper"],
                l_match=cfg["l_match"],
                compute_topo_log=cfg["topo"],
                compute_dis_slices=False,
                include_probe_records=False,
            )
            res_s["sensitivity_axis"] = cfg["axis"]
            sensitivity_results[dkey][tag] = res_s
            exploratory_flat_slices[f"{dkey}__{tag}"] = res_s

    fam_exploratory = _apply_slice_and_family_multiplicity(
        exploratory_flat_slices, core_graph_and_sem, "exploratory_wp_sensitivity_grid"
    )
    print(f"Completed 15-setting WP* sweep in {time.perf_counter()-ts:.2f}s")

    # 5. Save outputs
    summary_path = out_dir / "exp3_g38_summary.json"
    summary_path.write_text(json.dumps({
        "experiment": "exp3_gutenberg38_neurocomputing_audit",
        "elapsed_seconds": time.perf_counter() - t0,
        "minilm_g38_npz_sha256": act_npz_sha,
        "corpus_manifest_sha256": hashlib.sha256(man_path.read_bytes()).hexdigest().lower(),
        "book_sha256_map": book_shas,
        "signflip_protocol": {
            "exact_enum_max_g": 20,
            "mc_reps_gt_20": 100_000,
            "mc_seed": 20261209,
            "mc_correction": "(c+1)/(B+1)",
        },
        "regime_metadata": regime_meta,
        "multiplicity_families": {
            "table5_gutenberg_tfidf_primary": fam_t5,
            "table5_matched_and_dis": fam_t5_matched,
            "table6_gutenberg_minilm": fam_t6_gut,
            "table6_locomo10": fam_t6_loc,
        },
        "datasets": baseline_results,
        "locomo_mean_balanced_wp": locomo_mb,
    }, indent=2) + "\n", encoding="utf-8")

    sens_path = out_dir / "exp3_g38_wp_sensitivity.json"
    sens_path.write_text(json.dumps({
        "experiment": "exp3_gutenberg38_wp_sensitivity_sweep",
        "operator_params_fixed": {"L_op": L_OP, "lam_op": LAM_OP, "ppr_alpha": ALPHA_PPR},
        "exploratory_family": fam_exploratory,
        "sensitivity_by_dataset": sensitivity_results,
    }, indent=2) + "\n", encoding="utf-8")

    probes_path = out_dir / "exp3_g38_probes.json"
    probes_path.write_text(json.dumps({
        "experiment": "exp3_gutenberg38_probes",
        "probes_by_dataset": probe_level_export,
    }, indent=2) + "\n", encoding="utf-8")

    # Export CSV
    rows_csv: list[dict[str, Any]] = []
    for dkey in ("gutenberg_a", "gutenberg_b", "gutenberg_c", "locomo10"):
        ds = baseline_results[dkey]
        for sname, sdata in ds.items():
            for mname, m in sdata["methods"].items():
                if not m or m.get("n", 0) == 0:
                    continue
                mult = m.get("multiplicity", {})
                if dkey == "locomo10":
                    mf = mult.get("table6_locomo10", {})
                    fam_lbl = "table6_locomo10"
                elif mname in ("sem_minilm", "hybrid_minilm", "hybrid_minilm_rewired") or "minilm" in sname:
                    mf = mult.get("table6_gutenberg_minilm", {})
                    fam_lbl = "table6_gutenberg_minilm"
                else:
                    mf = mult.get("table5_gutenberg_tfidf_primary", mult.get("table5_matched_and_dis", {}))
                    fam_lbl = "table5_gutenberg_tfidf_primary" if "table5_gutenberg_tfidf_primary" in mult else "table5_matched_and_dis"
                rows_csv.append({
                    "dataset": dkey,
                    "stage": sname,
                    "method": mname,
                    "n": m["n"],
                    "g_eff": m["g_eff"],
                    "max_smd_5obs": sdata.get("max_smd_5obs"),
                    "win_rate_pooled": m["win_rate_pooled"],
                    "ci95_boot10k_lo": m["ci95_boot_10000"][0],
                    "ci95_boot10k_hi": m["ci95_boot_10000"][1],
                    "ci95_t_lo": m["ci95_cluster_t"][0],
                    "ci95_t_hi": m["ci95_cluster_t"][1],
                    "ci90_boot10k_lo": m["ci90_boot_10000"][0],
                    "ci90_boot10k_hi": m["ci90_boot_10000"][1],
                    "ci90_t_lo": m["ci90_cluster_t"][0],
                    "ci90_t_hi": m["ci90_cluster_t"][1],
                    "signflip_mode": m["primary_signflip_H0_sym"]["mode"],
                    "p_signflip_H0_sym": m["primary_signflip_H0_sym"]["p_two_sided"],
                    "p_cluster_t_H0_mean": m["robustness_cluster_t_H0_mean"]["p_two_sided"],
                    "p_boot_null_H0_mean": m["robustness_boot_null_H0_mean"]["p_two_sided"],
                    "mult_family": fam_lbl,
                    "p_holm_within_slice_signflip": mf.get("within_slice_holm_signflip", ""),
                    "q_bh_global_signflip": mf.get("global_bh_q_signflip", ""),
                    "tost005_boot_in": m["tost_primary_005"]["boot_90ci_inside"],
                    "tost005_t_in": m["tost_primary_005"]["cluster_t_90ci_inside"],
                    "tost005_status": m["tost_primary_005"]["status"],
                    "tost003_status": m["tost_strict_003"]["status"],
                })
    csv_path = out_dir / "exp3_g38_cluster_stats_tost.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    print(f"\nSaved all Exp 3 G38 artifacts to {out_dir} in {time.perf_counter()-t0:.2f}s.")


if __name__ == "__main__":
    main()
