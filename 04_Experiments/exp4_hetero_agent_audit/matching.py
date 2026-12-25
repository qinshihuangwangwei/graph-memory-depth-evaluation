"""Heterogeneous 5-observable matching, WP* (Greedy vs Optimal Bipartite / Mean-Balanced),
Semantic-Disconnect (DIS), and Leave-One-Conversation-Out Topo-Log for Module B.

Explicitly separates TWO observable suites (never conflating utterance length with
the original paper's type-level stream frequency):
  1. `heterogeneous_operational` (PRIMARY):
     (log1p(word_len), log1p(n_utt - turn_idx), log1p(deg_unw), log1p(deg_w), bfs)
  2. `original_inspired` (SECONDARY PARALLEL REPORT):
     (const 1.0 [degenerate instance freq], log1p(n_utt - turn_idx), log1p(deg_unw),
      log1p(deg_w), bfs) — explicitly exposing non-transferability of item #1.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from exp4_hetero_agent_audit.bipartite_graph import BipartiteMemoryGraph
from exp4_hetero_agent_audit.config import (
    CALIPER_5OBS_INF,
    TIE_TOL,
    WP_DIST_CALIPER,
    WP_RANK_CALIPER,
    WP_WT_CALIPER,
)
from exp4_hetero_agent_audit.data_loader import ConversationSignal

HETERO_FEATURE_NAMES = (
    "log_word_len_new_op",
    "log_retro_end_dist_proxy",
    "log_deg_unw_strict",
    "log_deg_w_strict",
    "bfs_bipartite_strict",
)

ORIG_INSPIRED_FEATURE_NAMES = (
    "const_instance_freq_untransferable",
    "log_retro_end_dist_proxy",
    "log_deg_unw_strict",
    "log_deg_w_strict",
    "bfs_bipartite_strict",
)


def compute_smd(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
    """Absolute Standardized Mean Difference between matched target & negative arrays."""
    if len(x_pos) < 2:
        return 0.0
    v = 0.5 * (float(np.var(x_pos, ddof=1)) + float(np.var(x_neg, ddof=1)))
    if v <= 1e-12:
        return 0.0
    return float(abs(float(np.mean(x_pos)) - float(np.mean(x_neg))) / np.sqrt(v))


def compute_feature_smds(
    feats_pos: np.ndarray,
    feats_neg: np.ndarray,
    feature_names: tuple[str, ...],
) -> dict[str, float]:
    out = {
        fname: compute_smd(feats_pos[:, j], feats_neg[:, j])
        for j, fname in enumerate(feature_names)
    }
    out["max_smd"] = float(max(out.values())) if out else 0.0
    return out


def build_utterance_feature_matrix(
    signal: ConversationSignal,
    graph: BipartiteMemoryGraph,
    bfs_all: np.ndarray,
    *,
    suite: str = "heterogeneous_operational",
) -> np.ndarray:
    """Build (n_utt, 5) local observable matrix for all utterances given query BFS."""
    n_utt = graph.n_utt
    word_lens = np.array([u.word_count_raw for u in signal.utterances], dtype=np.float64)
    retro_dist = np.array([n_utt - u.turn_idx for u in signal.utterances], dtype=np.float64)
    deg_unw = graph.deg_unw[:n_utt].astype(np.float64)
    deg_w = graph.deg_w[:n_utt].astype(np.float64)
    bfs_u = bfs_all[:n_utt]
    bfs_coded = np.where(bfs_u >= 0, bfs_u.astype(np.float64), 10.0)

    if suite == "heterogeneous_operational":
        col0 = np.log1p(word_lens)
    elif suite == "original_inspired":
        # Instance-level utterance appears exactly once in conversation -> constant log1p(1)
        col0 = np.full(n_utt, np.log1p(1.0), dtype=np.float64)
    else:
        raise ValueError(f"Unknown observable suite: {suite}")

    return np.column_stack([
        col0,
        np.log1p(retro_dist),
        np.log1p(deg_unw),
        np.log1p(deg_w),
        bfs_coded,
    ])


def standardize_features_over_pool(feats: np.ndarray) -> np.ndarray:
    """Standardize feature columns over V_utt (zero-variance columns map to 0)."""
    mu = feats.mean(axis=0)
    sd = feats.std(axis=0, ddof=0)
    return np.where(sd > 1e-9, (feats - mu) / np.where(sd > 1e-9, sd, 1.0), 0.0)


def compute_bipartite_wp_rank_z(wp_utt: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compute rank-quantile standardized walk profile over V_utt on active hops.

    On a bipartite graph with entity-only seeds S(o_q) <= V_ent, even hops (l=2)
    are identically zero on V_utt; we automatically select active columns with
    non-zero variance (typically odd hops l=1,3 for L=3) so zero columns never
    distort Euclidean walk distances.
    """
    n_utt, L = wp_utt.shape
    active_cols: list[int] = []
    cols_z: list[np.ndarray] = []
    for j in range(L):
        col = wp_utt[:, j]
        if float(np.std(col, ddof=0)) <= 1e-15:
            continue
        r = rankdata(col) / (n_utt + 1.0)
        sd = float(np.std(r, ddof=0))
        z = (r - float(np.mean(r))) / sd if sd > 1e-12 else np.zeros(n_utt, dtype=np.float64)
        active_cols.append(j + 1)  # 1-indexed hop number
        cols_z.append(z)
    if not cols_z:
        return np.zeros((n_utt, 1), dtype=np.float64), []
    return np.column_stack(cols_z), active_cols


def match_single_probe_greedy(
    target_idx: int,
    neg_pool: np.ndarray,
    fz: np.ndarray,
    bfs_utt: np.ndarray,
    wp_z: np.ndarray,
    *,
    caliper_5obs: float = CALIPER_5OBS_INF,
    wp_wt_caliper: float = WP_WT_CALIPER,
    wp_dist_caliper: float = WP_DIST_CALIPER,
    wp_rank_caliper: float = WP_RANK_CALIPER,
) -> dict[str, Any]:
    """Greedy nearest-neighbor 5-obs caliper and WP* caliper matching for one probe.

    Also returns the complete WP*-feasible negative set and distances so optimal
    bipartite / mean-balanced matching can optimize globally across the conversation.
    """
    diff_5 = np.abs(fz[neg_pool] - fz[target_idx])
    coord_5 = np.max(diff_5, axis=1)
    l2_5 = np.linalg.norm(diff_5, axis=1)

    mask_5 = (coord_5 <= caliper_5obs) & (bfs_utt[neg_pool] == bfs_utt[target_idx])
    caliper_5_ok = bool(np.any(mask_5))

    if not caliper_5_ok:
        return {
            "caliper_5_ok": False,
            "matched_5_neg": None,
            "wp_ok": False,
            "wp_greedy_neg": None,
            "wp_feasible_negs": np.array([], dtype=np.int64),
            "wp_feasible_l2_joint": np.array([], dtype=np.float64),
            "wp_feasible_delta_wp_mean": np.array([], dtype=np.float64),
        }

    valid_5 = np.flatnonzero(mask_5)
    best_5_pos = int(valid_5[int(np.argmin(l2_5[valid_5]))])
    matched_5_neg = int(neg_pool[best_5_pos])

    cand_5_nodes = neg_pool[valid_5]
    wp_diff_vec = wp_z[target_idx] - wp_z[cand_5_nodes]  # target - neg
    wp_coord = np.max(np.abs(wp_diff_vec), axis=1)
    wt_diff = np.abs(fz[cand_5_nodes, 3] - fz[target_idx, 3])
    dist_diff = np.abs(fz[cand_5_nodes, 1] - fz[target_idx, 1])

    mask_wp = (wp_coord <= wp_rank_caliper) & (wt_diff <= wp_wt_caliper) & (dist_diff <= wp_dist_caliper)
    if not np.any(mask_wp):
        return {
            "caliper_5_ok": True,
            "matched_5_neg": matched_5_neg,
            "wp_ok": False,
            "wp_greedy_neg": None,
            "wp_feasible_negs": np.array([], dtype=np.int64),
            "wp_feasible_l2_joint": np.array([], dtype=np.float64),
            "wp_feasible_delta_wp_mean": np.array([], dtype=np.float64),
        }

    sub_idx = np.flatnonzero(mask_wp)
    feas_negs = cand_5_nodes[sub_idx]
    l2_wp = np.linalg.norm(wp_diff_vec[sub_idx], axis=1)
    l2_joint = np.sqrt(l2_5[valid_5[sub_idx]] ** 2 + l2_wp ** 2)
    delta_wp_mean = np.mean(wp_diff_vec[sub_idx], axis=1)  # signed mean(z_wp(a*) - z_wp(b))

    best_wp_local = int(np.argmin(l2_joint))
    return {
        "caliper_5_ok": True,
        "matched_5_neg": matched_5_neg,
        "wp_ok": True,
        "wp_greedy_neg": int(feas_negs[best_wp_local]),
        "wp_feasible_negs": feas_negs.astype(np.int64),
        "wp_feasible_l2_joint": l2_joint.astype(np.float64),
        "wp_feasible_delta_wp_mean": delta_wp_mean.astype(np.float64),
    }


def solve_optimal_bipartite_wp_matching(
    wp_probe_candidates: list[dict[str, Any]],
    n_utt: int,
    *,
    mean_balance: bool = True,
) -> tuple[list[int | None], dict[str, Any]]:
    """Solve conversation-level Optimal Bipartite (no-replacement) WP* matching
    via `scipy.optimize.linear_sum_assignment`.

    When `mean_balance=True`, performs strictly win-credit-blind Lagrangian bisection on
    a single scalar tilt `mu` applied to the signed covariate `delta_wp_mean`
    (cost = l2_joint + mu * delta_wp_mean) to drive conversation-level mean(Delta z_wp)
    toward 0 without touching any retrieval score or outcome!

    Returns:
      - list of matched negative utterance indices (None if infeasible in no-replacement assignment)
      - diagnostic dict (n_matched, optimal_mu, achieved_mean_delta_wp)
    """
    n_q = len(wp_probe_candidates)
    if n_q == 0:
        return [], {"n_matched": 0, "optimal_mu": 0.0, "achieved_mean_delta_wp": 0.0}

    BIG_M = 1e6

    def _solve_for_mu(mu: float) -> tuple[list[int | None], float, int]:
        # Allow unmatched fallback dummy columns so infeasible queries don't break assignment
        n_cols = n_utt + n_q
        cost = np.full((n_q, n_cols), BIG_M, dtype=np.float64)
        delta_lookup: dict[tuple[int, int], float] = {}

        for qi, rec in enumerate(wp_probe_candidates):
            # Dummy column costs BIG_M * 0.5 (strictly worse than any real feasible edge,
            # strictly better than impossible BIG_M edges)
            cost[qi, n_utt + qi] = BIG_M * 0.5
            negs = rec["wp_feasible_negs"]
            l2s = rec["wp_feasible_l2_joint"]
            d_wps = rec["wp_feasible_delta_wp_mean"]
            for k in range(len(negs)):
                b = int(negs[k])
                c_val = float(l2s[k] + mu * d_wps[k])
                # Shift by +100 so all feasible edges remain strictly positive and << BIG_M*0.5
                cost[qi, b] = 100.0 + c_val
                delta_lookup[(qi, b)] = float(d_wps[k])

        row_ind, col_ind = linear_sum_assignment(cost)
        assigned: list[int | None] = [None] * n_q
        deltas: list[float] = []
        for r, c in zip(row_ind, col_ind):
            if c < n_utt and (int(r), int(c)) in delta_lookup:
                assigned[int(r)] = int(c)
                deltas.append(delta_lookup[(int(r), int(c))])
        mean_d = float(np.mean(deltas)) if deltas else 0.0
        return assigned, mean_d, len(deltas)

    # First solve pure optimal bipartite assignment (mu = 0)
    best_assigned, best_mean_d, best_cnt = _solve_for_mu(0.0)
    best_mu = 0.0

    if not mean_balance or best_cnt == 0 or abs(best_mean_d) <= 1e-4:
        return best_assigned, {
            "n_matched": best_cnt,
            "optimal_mu": best_mu,
            "achieved_mean_delta_wp": best_mean_d,
            "mu0_mean_delta_wp": best_mean_d,
        }

    # Win-credit-blind bisection on scalar Lagrangian multiplier mu to zero out mean(Delta z_wp)
    # Increasing mu penalizes positive delta_wp_mean -> lowers mean(Delta z_wp).
    mu0_mean_d = best_mean_d
    lo, hi = -8.0, 8.0
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        ass_m, mean_m, cnt_m = _solve_for_mu(mid)
        if cnt_m == best_cnt and abs(mean_m) < abs(best_mean_d):
            best_assigned, best_mean_d, best_mu = ass_m, mean_m, mid
        if mean_m > 0.0:
            lo = mid
        else:
            hi = mid

    # Win-credit-blind no-replacement coordinate mean-balancing refinement:
    # handles discrete jumps at mu* by swapping one matched query at a time to an
    # unused feasible WP* negative that strictly reduces |mean(Delta z_wp)| with
    # minimum joint covariate distance penalty (zero outcome/score access).
    used_negs = {b for b in best_assigned if b is not None}
    cur_deltas: dict[int, float] = {}
    cur_l2s: dict[int, float] = {}
    for qi, b in enumerate(best_assigned):
        if b is None:
            continue
        rec = wp_probe_candidates[qi]
        pos_arr = np.flatnonzero(rec["wp_feasible_negs"] == b)
        if len(pos_arr) > 0:
            k0 = int(pos_arr[0])
            cur_deltas[qi] = float(rec["wp_feasible_delta_wp_mean"][k0])
            cur_l2s[qi] = float(rec["wp_feasible_l2_joint"][k0])

    if cur_deltas:
        total_delta = sum(cur_deltas.values())
        n_m = len(cur_deltas)
        for _ in range(n_m):
            if abs(total_delta / n_m) <= 1e-4:
                break
            best_move = None  # (l2_penalty, new_abs_sum, qi, old_b, new_b, new_d, new_l2)
            cur_abs = abs(total_delta)
            for qi, old_b in enumerate(best_assigned):
                if old_b is None or qi not in cur_deltas:
                    continue
                old_d = cur_deltas[qi]
                old_l2 = cur_l2s[qi]
                rec = wp_probe_candidates[qi]
                negs = rec["wp_feasible_negs"]
                l2s = rec["wp_feasible_l2_joint"]
                d_wps = rec["wp_feasible_delta_wp_mean"]
                for k in range(len(negs)):
                    cand_b = int(negs[k])
                    if cand_b == old_b or cand_b in used_negs:
                        continue
                    cand_d = float(d_wps[k])
                    new_sum = total_delta - old_d + cand_d
                    new_abs = abs(new_sum)
                    if new_abs < cur_abs - 1e-9:
                        pen = float(l2s[k]) - old_l2
                        cand_tuple = (pen, new_abs, qi, old_b, cand_b, cand_d, float(l2s[k]))
                        if best_move is None or cand_tuple < best_move:
                            best_move = cand_tuple
            if best_move is None:
                break
            _, _, qi_m, old_b_m, new_b_m, new_d_m, new_l2_m = best_move
            used_negs.remove(old_b_m)
            used_negs.add(new_b_m)
            best_assigned[qi_m] = new_b_m
            total_delta = total_delta - cur_deltas[qi_m] + new_d_m
            cur_deltas[qi_m] = new_d_m
            cur_l2s[qi_m] = new_l2_m
        best_mean_d = float(total_delta / n_m)

    return best_assigned, {
        "n_matched": best_cnt,
        "optimal_mu": float(best_mu),
        "achieved_mean_delta_wp": float(best_mean_d),
        "mu0_mean_delta_wp": float(mu0_mean_d),
    }


def evaluate_topo_log_loco(
    conv_ids: list[str],
    feats_pos: np.ndarray,
    feats_neg: np.ndarray,
    feats_rand: np.ndarray,
) -> tuple[list[str], list[float], dict[str, Any]]:
    """Leave-One-Conversation-Out L2-regularized Logistic Regression baseline (C=1.0).

    Strict zero cross-conversation leakage:
      - StandardScaler and LogisticRegression are fit EXCLUSIVELY on the other G-1
        conversations (stacking positive targets with unmatched random negatives).
      - Evaluated on held-out conversation's (pos, neg) pairs with symmetric 0.5 tie credit.
    """
    if len(conv_ids) == 0:
        return [], [], {"n_folds": 0}

    c_arr = np.asarray(conv_ids)
    unique_convs = sorted(set(conv_ids))
    out_convs: list[str] = []
    out_wins: list[float] = []
    fold_meta: list[dict[str, Any]] = []

    for held_out in unique_convs:
        tr = c_arr != held_out
        te = c_arr == held_out
        if int(tr.sum()) < 5 or int(te.sum()) == 0:
            continue
        X_tr = np.vstack([feats_pos[tr], feats_rand[tr]])
        y_tr = np.concatenate([np.ones(int(tr.sum())), np.zeros(int(tr.sum()))])

        scaler = StandardScaler().fit(X_tr)
        clf = LogisticRegression(C=1.0, max_iter=500).fit(scaler.transform(X_tr), y_tr)

        p_pos = clf.predict_proba(scaler.transform(feats_pos[te]))[:, 1]
        p_neg = clf.predict_proba(scaler.transform(feats_neg[te]))[:, 1]

        wins = np.where(
            p_pos > p_neg + TIE_TOL,
            1.0,
            np.where(np.abs(p_pos - p_neg) <= TIE_TOL, 0.5, 0.0),
        )
        out_convs.extend([held_out] * int(te.sum()))
        out_wins.extend(wins.tolist())
        fold_meta.append({
            "held_out_conv": held_out,
            "n_train_pairs": int(tr.sum()),
            "n_test_pairs": int(te.sum()),
            "scaler_mean": [float(x) for x in scaler.mean_],
            "coef": [float(x) for x in clf.coef_[0]],
        })

    return out_convs, out_wins, {"n_folds": len(fold_meta), "folds": fold_meta}
