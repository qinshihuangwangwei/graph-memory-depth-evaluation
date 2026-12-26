"""Task 1 evaluation on QMSum (G=232 meetings, 1,576 specific queries):
Replicates LoCoMo turn-level protocol: full-list MRR (Table 5), fixed-row matching
designs (Table 6), 1-hop tie-stratified shift decomposition (Fig. 1B), Eq. (17) exact
minimum reversal edit radius (HiGHS MILP), Table 7 paired contrasts, and fixed/open
joint MILP bounds across 1%-5% slack (r2/bounds.py).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.feature_extraction.text import CountVectorizer

sys.dont_write_bytecode = True

SUP_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ["QMSUM_RAW_CACHE"]) if os.environ.get("QMSUM_RAW_CACHE") else (SUP_ROOT / "_raw_cache")
OUT_DIR = SUP_ROOT / "results" / "task1_qmsum"

sys.path.insert(0, str(EXP_DIR))
from exp4_hetero_agent_audit.bipartite_graph import (
    assert_strict_bipartite_invariants,
    build_bipartite_graph,
)
from exp4_hetero_agent_audit.config import (
    CALIPER_5OBS_INF,
    DIFFUSION_L,
    DIFFUSION_LAMBDA,
    PPR_ALPHA,
    RECVNORM_TAU_MULT_PRIMARY,
    SEED_RANKING,
    TIE_TOL,
    WP_DIST_CALIPER,
    WP_RANK_CALIPER,
    WP_WT_CALIPER,
)
from exp4_hetero_agent_audit.matching import (
    compute_bipartite_wp_rank_z,
    solve_optimal_bipartite_wp_matching,
    standardize_features_over_pool,
)
from exp4_hetero_agent_audit.operators import (
    bfs_distances_from_seed,
    build_seed_s1_dense_entity,
    score_graph_p,
    score_hybrid_pool,
    score_ppr,
    score_recv_norm_tau,
    walk_profile,
)
from exp4_hetero_agent_audit.stats_cluster import summarize_cluster_inference


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def credit(g: np.ndarray) -> np.ndarray:
    return (g > TIE_TOL).astype(np.float64) + 0.5 * (np.abs(g) <= TIE_TOL)


def expected_rr(values: np.ndarray, evidence: list[int] | tuple[int, ...]) -> float:
    """Exact tie-integrated MRR matching collect.py and r2/lists.py without overflow."""
    order = np.argsort(-values)
    hits = np.isin(order, evidence)
    j = int(np.argmax(hits))
    assert hits[j]
    i = 0
    while True:
        end = i + int(np.searchsorted(-values[order[i:]], -values[order[i]] + TIE_TOL, side="right"))
        if end > j:
            break
        i = end
    m = end - i
    r = int(hits[i:end].sum())
    if m == 1:
        return 1.0 / (i + 1)
    k = np.arange(1, m - r + 2, dtype=np.float64)
    prob = np.cumprod(np.r_[1.0, 1.0 - r / (m - k[:-1] + 1.0)]) * r / (m - k + 1.0)
    return float(prob @ (1.0 / (i + k)))


def compute_bm25_scores(utt_texts: list[str], queries: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    cv = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
    X = cv.fit_transform(utt_texts).tocsr()
    n = X.shape[0]
    df = (X > 0).sum(0).A1
    idf = np.log((n + 1.0) / (df + 0.5))
    lens = X.sum(1).A1
    mean_l = float(lens.mean()) if float(lens.mean()) > 0 else 1.0
    co = X.tocoo()
    vals = co.data * 2.2 / (co.data + 1.2 * (0.25 + 0.75 * lens[co.row] / mean_l)) * idf[co.col]
    B = sparse.csr_matrix((vals, (co.row, co.col)), shape=X.shape)
    Q_mat = cv.transform([q["question"] for q in queries])
    scores = (B @ Q_mat.T).toarray()
    return {q["qa_uid"]: scores[:, qi] for qi, q in enumerate(queries)}


def build_feature_matrix_qmsum(
    word_counts: list[int],
    n_utt: int,
    deg_unw: np.ndarray,
    deg_w: np.ndarray,
    bfs_all: np.ndarray,
) -> np.ndarray:
    """Exact 5-observable suite (`heterogeneous_operational`):
    (log1p(word_len), log1p(n_utt - turn_idx), log1p(deg_unw), log1p(deg_w), bfs_coded).
    """
    wl = np.asarray(word_counts, dtype=np.float64)
    retro = np.asarray([n_utt - idx for idx in range(n_utt)], dtype=np.float64)
    du = deg_unw[:n_utt].astype(np.float64)
    dw = deg_w[:n_utt].astype(np.float64)
    bfs_u = bfs_all[:n_utt]
    bfs_coded = np.where(bfs_u >= 0, bfs_u.astype(np.float64), 10.0)
    return np.column_stack([
        np.log1p(wl),
        np.log1p(retro),
        np.log1p(du),
        np.log1p(dw),
        bfs_coded,
    ])


def solve_distance_matching(
    candidates: list[dict[str, Any]],
    n_utt: int,
) -> list[int | None]:
    """Per-meeting exact minimum-distance no-reuse matching (matching solve(..., mean_balance=False))."""
    return solve_optimal_bipartite_wp_matching(candidates, n_utt, mean_balance=False)[0]


def linear_assignment_bounds(i_idx: np.ndarray, j_idx: np.ndarray, v: np.ndarray, n_rows: int) -> tuple[float, float]:
    n_cols = int(j_idx.max()) + 1
    out = []
    for sign in (1.0, -1.0):
        C = np.full((n_rows, n_cols), np.inf, dtype=np.float64)
        C[i_idx, j_idx] = sign * v
        r, c = linear_sum_assignment(C)
        assert len(c) == n_rows and np.isfinite(C[r, c]).all()
        out.append(float(sign * C[r, c].sum()))
    return out[0], out[1]


def milp_cluster_solver(
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    K: int,
    c: np.ndarray,
    h: np.ndarray,
    C_cap: float,
    B_cap: float,
    obj: np.ndarray,
    seconds: float = 15.0,
):
    m = len(i_idx)
    a = np.arange(m)
    R = np.r_[i_idx, j_idx + int(i_idx.max()) + 1]
    A_inc = coo_matrix((np.ones(2 * m), (R, np.tile(a, 2))), shape=(int(R.max()) + 1, m)).tocsc()
    lb = np.r_[np.zeros(A_inc.shape[0]), K, -100.0 * B_cap, -np.inf]
    ub = np.r_[np.ones(A_inc.shape[0]), K, 100.0 * B_cap, 100.0 * C_cap]
    A_full = vstack([A_inc, np.ones(m), 100.0 * h, 100.0 * c], format="csc")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options.*")
        return milp(
            obj,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(A_full, lb, ub),
            options={
                "time_limit": seconds,
                "mip_rel_gap": 0.0,
                "threads": 1,
                "mip_feasibility_tolerance": 1e-8,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-edit-radius", action="store_true", help="Compute edit_radius.json and exit.")
    args = parser.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading QMSum parsed NER & MiniLM embeddings...", flush=True)
    parsed = json.loads((CACHE_DIR / "qmsum_parsed_ner.json").read_text(encoding="utf-8"))
    texts_arr = json.loads((CACHE_DIR / "qmsum_unique_texts.json").read_text(encoding="utf-8"))
    emb_mat = np.load(CACHE_DIR / "qmsum_minilm_embeddings.npy").astype(np.float64)
    assert len(texts_arr) == len(emb_mat)
    lookup = {t: emb_mat[i] for i, t in enumerate(texts_arr)}

    meetings = parsed["meetings"]
    all_list_rows: list[dict[str, Any]] = []
    per_meeting_meta: list[dict[str, Any]] = []
    meeting_data: list[dict[str, Any]] = []

    hops_counts = {"both_1_3": 0, "only_1": 0, "only_3": 0, "neither": 0}
    total_raw_edges_5obs = 0
    total_raw_edges_wp = 0
    total_feasible_q_wp = 0
    total_entities = 0

    for m_idx, mt in enumerate(meetings):
        sid = mt["sample_id"]
        conv_idx = mt["conv_idx"]
        n_utt = mt["n_utt"]
        utt_texts = mt["utt_texts"]
        utt_wc = mt["utt_word_counts"]
        queries = mt["queries"]

        g = build_bipartite_graph(sid, mt["utterance_mentions"], weight_mode="tf")
        assert_strict_bipartite_invariants(g)
        total_entities += g.n_ent

        utt_emb_mat = np.vstack([lookup[t] for t in utt_texts])
        ent_emb_mat = (
            np.vstack([lookup[e] for e in g.entities])
            if g.n_ent > 0
            else np.zeros((0, utt_emb_mat.shape[1]), dtype=np.float64)
        )
        inv_root = 1.0 / np.sqrt(np.maximum(g.deg_w, 1.0))
        rng = np.random.default_rng(SEED_RANKING + conv_idx * 1009)
        bm25_map = compute_bm25_scores(utt_texts, queries)
        utt_pool = np.arange(n_utt, dtype=np.int64)

        full_q: list[dict[str, Any]] = []
        wp_cands: list[dict[str, Any]] = []
        feas_idx_u: list[int] = []

        for qi, q in enumerate(queries):
            uid = q["qa_uid"]
            ev = q["ev"]
            t_pos = int(ev[0])
            neg = np.setdiff1d(np.arange(n_utt), ev)

            v_q = lookup[q["question"]]
            s_dense = utt_emb_mat @ v_q
            q_ments = mt["question_mentions"].get(uid, [])
            o_q, _ = build_seed_s1_dense_entity(g, q_ments, q["question"], lookup, ent_emb_mat, rng=rng)

            a_full = score_graph_p(g, o_q, L=DIFFUSION_L, lam=DIFFUSION_LAMBDA)
            wp = walk_profile(g, o_q, L=3)[:n_utt]
            s_one = DIFFUSION_LAMBDA * wp[:, 0]
            np.testing.assert_allclose(a_full[:n_utt], s_one + (DIFFUSION_LAMBDA ** 3) * wp[:, 2], atol=1e-14, rtol=0)

            ppr_full = score_ppr(g, o_q, alpha=PPR_ALPHA)
            rec_full = score_recv_norm_tau(g, o_q, L=DIFFUSION_L, lam=DIFFUSION_LAMBDA, tau_mult=RECVNORM_TAU_MULT_PRIMARY, tau_scope="utt", a_precomputed=a_full)

            a_sym = np.zeros_like(o_q)
            v_sym = o_q.copy()
            for _ in range(3):
                v_sym = DIFFUSION_LAMBDA * inv_root * (g.W @ (inv_root * v_sym))
                a_sym += v_sym

            s_hyb, _ = score_hybrid_pool(s_dense, ppr_full[:n_utt], utt_pool)
            s_bm = bm25_map[uid]
            sd_d = float(np.std(s_dense)) or 1.0
            sd_b = float(np.std(s_bm)) or 1.0
            s_dense_bm = 0.5 * ((s_dense - float(np.mean(s_dense))) / sd_d + (s_bm - float(np.mean(s_bm))) / sd_b)

            methods = {
                "G": a_full[:n_utt],
                "One": s_one,
                "Sym": a_sym[:n_utt],
                "PPR": ppr_full[:n_utt],
                "Rec": rec_full[:n_utt],
                "Dense": s_dense,
                "Hybrid": s_hyb,
                "BM25": s_bm,
                "Dense+BM25": s_dense_bm,
            }

            rr_any = {k: expected_rr(val, ev) for k, val in methods.items()}
            rr_first = {k: expected_rr(val, [t_pos]) for k, val in methods.items()}
            unif = {k: float(credit(val[t_pos] - val[neg]).mean()) for k, val in methods.items()}

            bfs = bfs_distances_from_seed(g, o_q)
            z_raw, hops = compute_bipartite_wp_rank_z(wp)
            if hops == [1, 3]:
                hops_counts["both_1_3"] += 1
            elif hops == [1]:
                hops_counts["only_1"] += 1
            elif hops == [3]:
                hops_counts["only_3"] += 1
            else:
                hops_counts["neither"] += 1

            fz = standardize_features_over_pool(
                build_feature_matrix_qmsum(utt_wc, n_utt, g.deg_unw, g.deg_w, bfs)
            )
            df = fz[neg] - fz[t_pos]  # abs symmetric
            abs_df = np.abs(fz[t_pos] - fz[neg])
            local_mask = (np.max(abs_df, axis=1) <= CALIPER_5OBS_INF) & (bfs[neg] == bfs[t_pos])
            strict_mask = local_mask & (abs_df[:, 1] <= WP_DIST_CALIPER) & (abs_df[:, 3] <= WP_WT_CALIPER)

            if len(hops) > 0:
                dz = z_raw[t_pos] - z_raw[neg]  # shape (len(neg), len(hops))
                wp_mask = strict_mask & (np.max(np.abs(dz), axis=1) <= WP_RANK_CALIPER)
            else:
                dz = np.zeros((len(neg), 0), dtype=np.float64)
                wp_mask = np.zeros(len(neg), dtype=bool)

            total_raw_edges_5obs += int(local_mask.sum())
            total_raw_edges_wp += int(wp_mask.sum())

            wp_idx = np.flatnonzero(wp_mask)
            wp_negs = neg[wp_idx]
            if len(wp_negs) > 0:
                l2_5_sq = np.sum(abs_df[wp_idx] ** 2, axis=1)
                l2_wp_sq = np.sum(dz[wp_idx] ** 2, axis=1)
                l2_joint = np.sqrt(l2_5_sq + l2_wp_sq)
                delta_mean = np.mean(dz[wp_idx], axis=1)
            else:
                l2_joint = np.array([], dtype=np.float64)
                delta_mean = np.array([], dtype=np.float64)

            cand_dict = {
                "wp_feasible_negs": wp_negs.astype(np.int64),
                "wp_feasible_l2_joint": l2_joint.astype(np.float64),
                "wp_feasible_delta_wp_mean": delta_mean.astype(np.float64),
            }
            if len(wp_negs) > 0:
                feas_idx_u.append(qi)
                wp_cands.append(cand_dict)

            # Build auxiliary masks on all `neg` for Table 6 designs on retained queries later
            z1 = dz[:, hops.index(1)] if 1 in hops else None
            z3 = dz[:, hops.index(3)] if 3 in hops else None

            full_q.append({
                "qi": qi,
                "uid": uid,
                "sid": sid,
                "t": t_pos,
                "neg": neg,
                "abs_df": abs_df,
                "local_mask": local_mask,
                "strict_mask": strict_mask,
                "dz": dz,
                "z1": z1,
                "z3": z3,
                "hops": hops,
                "cand_wp": cand_dict,
                "methods": methods,
                "rr_any": rr_any,
                "rr_first": rr_first,
                "unif": unif,
            })

            all_list_rows.append({
                "uid": uid,
                "sid": sid,
                "qi": qi,
                "n_utt": n_utt,
                "n_ev": len(ev),
                "wp_feasible": int(len(wp_negs) > 0),
                **{f"rr_any_{k}": v for k, v in rr_any.items()},
                **{f"rr_first_{k}": v for k, v in rr_first.items()},
                **{f"unif_{k}": v for k, v in unif.items()},
            })

        # Solve Reference (H) on all WP*-feasible queries in this meeting
        K_m = len(feas_idx_u)
        total_feasible_q_wp += K_m
        if K_m > 0:
            M_sparse = csr_matrix(
                (
                    np.ones(sum(len(c["wp_feasible_negs"]) for c in wp_cands)),
                    (
                        np.repeat(np.arange(K_m), [len(c["wp_feasible_negs"]) for c in wp_cands]),
                        np.concatenate([c["wp_feasible_negs"] for c in wp_cands]),
                    ),
                ),
                shape=(K_m, n_utt),
            )
            max_match_k = int((maximum_bipartite_matching(M_sparse, perm_type="column") >= 0).sum())
            assign_h, meta_h = solve_optimal_bipartite_wp_matching(wp_cands, n_utt, mean_balance=True)
            assert meta_h["n_matched"] == max_match_k, f"{sid}: {meta_h['n_matched']} != {max_match_k}"
            retained_pairs = [(feas_idx_u[pos], b) for pos, b in enumerate(assign_h) if b is not None]
        else:
            max_match_k = 0
            retained_pairs = []

        # Mark retained flag in all_list_rows
        retained_uids = {full_q[qi]["uid"] for qi, _ in retained_pairs}
        for row in all_list_rows[-len(queries):]:
            row["kept"] = int(row["uid"] in retained_uids)

        per_meeting_meta.append({
            "sample_id": sid,
            "split": mt["split"],
            "n_utt": n_utt,
            "n_ent": g.n_ent,
            "n_edges": int(g.B.nnz),
            "n_queries": len(queries),
            "n_feasible_wp": K_m,
            "K_retained": len(retained_pairs),
            "n_feasible_edges_wp": sum(len(c["wp_feasible_negs"]) for c in wp_cands),
        })

        if retained_pairs:
            meeting_data.append({
                "sid": sid,
                "n_utt": n_utt,
                "full_q": full_q,
                "feas_idx_u": feas_idx_u,
                "retained_pairs": retained_pairs,  # list of (qi, ref_b)
            })

        if (m_idx + 1) % 40 == 0 or (m_idx + 1) == len(meetings):
            print(f"  Scored & matched {m_idx+1}/232 meetings ({time.time()-t0:.1f}s)", flush=True)

    N_kept = sum(len(m["retained_pairs"]) for m in meeting_data)
    G_eff = len(meeting_data)
    print(f"QMSum retained: N={N_kept}/{len(all_list_rows)} queries across G_eff={G_eff}/{len(meetings)} meetings", flush=True)
    assert G_eff >= 50, f"G_eff={G_eff} < 50!"

    # =========================================================================
    # 1. Table 5: Full-List MRR & Paired Win Rates
    # =========================================================================
    df_lists = pd.DataFrame(all_list_rows)
    df_kept = df_lists[df_lists["kept"] == 1]

    # Build reference win rates for Table 5 "Matched" column
    method_order = ["G", "One", "Sym", "PPR", "Rec", "Dense", "Hybrid", "BM25", "Dense+BM25"]
    label_map = {
        "G": "Graph-P",
        "One": "One hop",
        "Sym": "Sym",
        "PPR": "PPR",
        "Rec": "Rec",
        "Dense": "Dense",
        "Hybrid": "Hybrid",
        "BM25": "BM25",
        "Dense+BM25": "Dense+BM25",
    }

    matched_ref_wins: dict[str, list[float]] = {k: [] for k in method_order}
    for md in meeting_data:
        for qi, ref_b in md["retained_pairs"]:
            qrec = md["full_q"][qi]
            t_pos = qrec["t"]
            for k in method_order:
                vals = qrec["methods"][k]
                matched_ref_wins[k].append(float(credit(np.array([vals[t_pos] - vals[ref_b]]))[0]))

    table5_rows = []
    for k in method_order:
        table5_rows.append({
            "Method": label_map[k],
            "mrr_any_all": float(df_lists[f"rr_any_{k}"].mean()),
            "mrr_any_kept": float(df_kept[f"rr_any_{k}"].mean()),
            "mrr_earliest_all": float(df_lists[f"rr_first_{k}"].mean()),
            "mrr_earliest_kept": float(df_kept[f"rr_first_{k}"].mean()),
            "win_earliest_uniform_kept": float(df_kept[f"unif_{k}"].mean()),
            "win_earliest_matched_kept": float(np.mean(matched_ref_wins[k])),
        })
    if not args.only_edit_radius:
        write_csv(OUT_DIR / "table5_full_list.csv", table5_rows)

    # =========================================================================
    # 2. Table 6: Reoptimized Fixed-Row Designs + CR1-t CIs
    # =========================================================================
    design_specs = [
        ("Local", "B", False),
        ("Tighter local", "B+", False),
        ("First hop", "E", False),
        ("Third hop", "F", False),
        ("Both, distance", "D", False),
        ("Both, mean", "H", True),
    ]

    # Store per-design per-query records for tie audit / Table 7 / MILP
    design_assignments: dict[str, dict[str, int]] = {code: {} for _, code, _ in design_specs}
    table6_rows = []
    h_minus_d_diffs: list[float] = []
    h_minus_d_clusters: list[str] = []

    for label, code, is_h in design_specs:
        edges_cnt = 0
        deltas: list[float] = []
        abs_deltas: list[float] = []
        g_wins: list[float] = []
        og_diffs: list[float] = []
        clusters: list[str] = []
        n_skipped_hop3 = 0

        for md in meeting_data:
            sid = md["sid"]
            n_utt = md["n_utt"]
            full_q = md["full_q"]
            ret = md["retained_pairs"]
            if is_h:
                chosen = [ref_b for _, ref_b in ret]
                cands_list = [full_q[qi]["cand_wp"] for qi, _ in ret]
            else:
                cands_list = []
                for qi, ref_b in ret:
                    qrec = full_q[qi]
                    neg = qrec["neg"]
                    abs_df = qrec["abs_df"]
                    loc = qrec["local_mask"]
                    st = qrec["strict_mask"]
                    dz = qrec["dz"]
                    if code == "B":
                        m = loc
                        c_vec = np.sqrt(np.sum(abs_df[m] ** 2, axis=1))
                    elif code == "B+":
                        m = st
                        c_vec = np.sqrt(np.sum(abs_df[m] ** 2, axis=1))
                    elif code == "E":
                        if qrec["z1"] is not None:
                            m = st & (np.abs(qrec["z1"]) <= WP_RANK_CALIPER)
                            c_vec = np.sqrt(np.sum(abs_df[m] ** 2, axis=1) + qrec["z1"][m] ** 2)
                        else:
                            m = st
                            c_vec = np.sqrt(np.sum(abs_df[m] ** 2, axis=1))
                    elif code == "F":
                        if qrec["z3"] is not None:
                            m = st & (np.abs(qrec["z3"]) <= WP_RANK_CALIPER)
                            c_vec = np.sqrt(np.sum(abs_df[m] ** 2, axis=1) + qrec["z3"][m] ** 2)
                        else:
                            n_skipped_hop3 += 1
                            m = st
                            c_vec = np.sqrt(np.sum(abs_df[m] ** 2, axis=1))
                    elif code == "D":
                        cands_list.append(qrec["cand_wp"])
                        continue
                    else:
                        raise ValueError(code)
                    negs_m = neg[m]
                    dm_m = np.mean(dz[m], axis=1) if dz.shape[1] > 0 else np.zeros(len(negs_m))
                    cands_list.append({
                        "wp_feasible_negs": negs_m.astype(np.int64),
                        "wp_feasible_l2_joint": c_vec.astype(np.float64),
                        "wp_feasible_delta_wp_mean": dm_m.astype(np.float64),
                    })
                chosen_raw = solve_distance_matching(cands_list, n_utt)
                assert all(x is not None for x in chosen_raw), f"Design {code} incomplete in {sid}"
                chosen = [int(x) for x in chosen_raw]  # type: ignore[arg-type]

            for (qi, _), b_sel, cand in zip(ret, chosen, cands_list):
                qrec = full_q[qi]
                t_pos = qrec["t"]
                edges_cnt += len(cand["wp_feasible_negs"])
                pos = int(np.flatnonzero(cand["wp_feasible_negs"] == b_sel)[0])
                h_val = float(cand["wp_feasible_delta_wp_mean"][pos])
                deltas.append(h_val)
                abs_deltas.append(abs(h_val))
                g_score = float(credit(np.array([qrec["methods"]["G"][t_pos] - qrec["methods"]["G"][b_sel]]))[0])
                one_score = float(credit(np.array([qrec["methods"]["One"][t_pos] - qrec["methods"]["One"][b_sel]]))[0])
                g_wins.append(g_score)
                og_diffs.append(one_score - g_score)
                clusters.append(sid)
                design_assignments[code][qrec["uid"]] = b_sel

        inf = summarize_cluster_inference(clusters, og_diffs, null_value=0.0, estimand_name=f"Table6:{code}")
        ci95 = inf["cr1_cluster_t"]["ci95"]
        table6_rows.append({
            "Criterion": label,
            "Code": code,
            "N": len(og_diffs),
            "G_eff": inf["g_eff"],
            "Edges": edges_cnt,
            "Mean_delta": float(np.mean(deltas)),
            "Mean_abs_delta": float(np.mean(abs_deltas)),
            "Graph_P": float(np.mean(g_wins)),
            "Difference": float(inf["pooled_mean"]),
            "CR1_SE": float(inf["cr1_cluster_t"]["se"]),
            "CI95_lo": float(ci95[0]),
            "CI95_hi": float(ci95[1]),
            "p_cr1_t": float(inf["cr1_cluster_t"]["p_two_sided"]),
            "p_flip": float(inf["sign_flip_primary"]["p_two_sided_pooled"]),
            "n_no_hop3": n_skipped_hop3,
        })

    # Shift H - D CR1-t CI
    d_og = []
    h_og = []
    for md in meeting_data:
        for qi, _ in md["retained_pairs"]:
            qrec = md["full_q"][qi]
            uid = qrec["uid"]
            t_pos = qrec["t"]
            bD = design_assignments["D"][uid]
            bH = design_assignments["H"][uid]
            vD = float(credit(np.array([qrec["methods"]["One"][t_pos] - qrec["methods"]["One"][bD]]))[0]) - float(credit(np.array([qrec["methods"]["G"][t_pos] - qrec["methods"]["G"][bD]]))[0])
            vH = float(credit(np.array([qrec["methods"]["One"][t_pos] - qrec["methods"]["One"][bH]]))[0]) - float(credit(np.array([qrec["methods"]["G"][t_pos] - qrec["methods"]["G"][bH]]))[0])
            h_minus_d_diffs.append(vH - vD)
            h_minus_d_clusters.append(md["sid"])
            d_og.append(vD)
            h_og.append(vH)
    shift_inf = summarize_cluster_inference(h_minus_d_clusters, h_minus_d_diffs, null_value=0.0, estimand_name="Shift_H_minus_D")
    if not args.only_edit_radius:
        write_csv(OUT_DIR / "table6_fixed_designs.csv", table6_rows)

    # =========================================================================
    # 3. 1-Hop Tie-Stratified Shift Decomposition (Fig. 1B / r2/audit.py)
    # =========================================================================
    tie_records = []
    for md in meeting_data:
        sid = md["sid"]
        for qi, _ in md["retained_pairs"]:
            qrec = md["full_q"][qi]
            uid = qrec["uid"]
            t_pos = qrec["t"]
            bD = design_assignments["D"][uid]
            bH = design_assignments["H"][uid]
            o_t = float(qrec["methods"]["One"][t_pos])
            g_t = float(qrec["methods"]["G"][t_pos])
            o_bD = float(qrec["methods"]["One"][bD])
            g_bD = float(qrec["methods"]["G"][bD])
            o_bH = float(qrec["methods"]["One"][bH])
            g_bH = float(qrec["methods"]["G"][bH])
            tie_records.append({
                "uid": uid,
                "sid": sid,
                "bD": bD,
                "bH": bH,
                "one_t": o_t,
                "one_bD": o_bD,
                "one_bH": o_bH,
                "d1D": o_t - o_bD,
                "d3D": g_t - g_bD,
                "d1H": o_t - o_bH,
                "d3H": g_t - g_bH,
            })

    df_tie = pd.DataFrame(tie_records)
    u = np.where(np.abs(df_tie[["d1D", "d3D"]].values) <= TIE_TOL, 0, np.sign(df_tie[["d1D", "d3D"]].values)).astype(int)
    v = np.where(np.abs(df_tie[["d1H", "d3H"]].values) <= TIE_TOL, 0, np.sign(df_tie[["d1H", "d3H"]].values)).astype(int)
    d_net = (u[:, 0] - u[:, 1]) / 2.0
    h_net = (v[:, 0] - v[:, 1]) / 2.0
    state = (u[:, 0] == 0).astype(int) * 2 + (v[:, 0] == 0).astype(int)
    changed = (df_tie["bD"] != df_tie["bH"]).to_numpy()
    both_zero_one = (
        (state == 3)
        & (np.abs(df_tie["one_t"].values) <= TIE_TOL)
        & (np.abs(df_tie["one_bD"].values) <= TIE_TOL)
        & (np.abs(df_tie["one_bH"].values) <= TIE_TOL)
    )
    assert np.all(d_net[~changed] == h_net[~changed])

    tie_rows = []
    strata_defs = [
        ("neither", state == 0),
        ("Honly", state == 1),
        ("Donly", state == 2),
        ("both", state == 3),
        ("both_zero_endpoints", both_zero_one),
        ("both_positive_endpoints", (state == 3) & (~both_zero_one)),
        ("all", np.ones(len(df_tie), dtype=bool)),
    ]
    for sname, m in strata_defs:
        row = {
            "stratum": sname,
            "n": int(m.sum()),
            "changed": int(changed[m].sum()),
            "D_net": float(d_net[m].sum()),
            "H_net": float(h_net[m].sum()),
            "shift": float((h_net - d_net)[m].sum()),
            "variation": float(np.abs(h_net - d_net)[m].sum()),
        }
        for key, arr in (("D", u), ("H", v)):
            tab = np.bincount(3 * (arr[m, 0] + 1) + (arr[m, 1] + 1), minlength=9)
            for (c1, c2), cnt in zip(itertools.product("LTW", repeat=2), tab):
                row[f"{key}{c1}{c2}"] = int(cnt)
            row[f"{key}_disagree"] = int(np.sum(arr[m, 0] != arr[m, 1]))
        tie_rows.append(row)
    if not args.only_edit_radius:
        write_csv(OUT_DIR / "tie_decomposition.csv", tie_rows)

    # =========================================================================
    # 4. Build Complete Edge Frame (`edges`) + Proxy Audit + Eq. 17 Edit Radius
    # =========================================================================
    edge_rows = []
    opposing_hop_edges = 0
    for md in meeting_data:
        sid = md["sid"]
        for qi, ref_b in md["retained_pairs"]:
            qrec = md["full_q"][qi]
            uid = qrec["uid"]
            t_pos = qrec["t"]
            bD = design_assignments["D"][uid]
            cand = qrec["cand_wp"]
            js = cand["wp_feasible_negs"]
            costs = cand["wp_feasible_l2_joint"]
            hs = cand["wp_feasible_delta_wp_mean"]
            z1_arr = qrec["z1"]
            z3_arr = qrec["z3"]
            neg = qrec["neg"]
            neg_pos_map = {int(b): k for k, b in enumerate(neg)}

            for loc_i, b in enumerate(js):
                b_int = int(b)
                k_neg = neg_pos_map[b_int]
                if z1_arr is not None and z3_arr is not None:
                    dz1 = float(z1_arr[k_neg])
                    dz3 = float(z3_arr[k_neg])
                    if (dz1 > TIE_TOL and dz3 < -TIE_TOL) or (dz1 < -TIE_TOL and dz3 > TIE_TOL):
                        opposing_hop_edges += 1
                gaps = {k: float(vals[t_pos] - vals[b_int]) for k, vals in qrec["methods"].items() if k in ("G", "One", "Sym", "PPR", "Rec", "Dense", "Hybrid")}
                edge_rows.append({
                    "sid": sid,
                    "i": qi,
                    "uid": uid,
                    "t": t_pos,
                    "b": b_int,
                    "fixed": 1,
                    "D": int(b_int == bD),
                    "H": int(b_int == ref_b),
                    "c": float(costs[loc_i]),
                    "h": float(hs[loc_i]),
                    **gaps,
                })

    # Add non-retained WP*-feasible queries (for open-membership MILP)
    for md in meeting_data:
        sid = md["sid"]
        ret_set = {qi for qi, _ in md["retained_pairs"]}
        for qi in md["feas_idx_u"]:
            if qi in ret_set:
                continue
            qrec = md["full_q"][qi]
            uid = qrec["uid"]
            t_pos = qrec["t"]
            cand = qrec["cand_wp"]
            js = cand["wp_feasible_negs"]
            costs = cand["wp_feasible_l2_joint"]
            hs = cand["wp_feasible_delta_wp_mean"]
            for loc_i, b in enumerate(js):
                b_int = int(b)
                gaps = {k: float(vals[t_pos] - vals[b_int]) for k, vals in qrec["methods"].items() if k in ("G", "One", "Sym", "PPR", "Rec", "Dense", "Hybrid")}
                edge_rows.append({
                    "sid": sid,
                    "i": qi,
                    "uid": uid,
                    "t": t_pos,
                    "b": b_int,
                    "fixed": 0,
                    "D": 0,
                    "H": 0,
                    "c": float(costs[loc_i]),
                    "h": float(hs[loc_i]),
                    **gaps,
                })

    df_edges = pd.DataFrame(edge_rows)

    # Sign Proxy J audit on fixed-row edges
    df_fixed_edges = df_edges[df_edges["fixed"] == 1].copy()
    g_cr = credit(df_fixed_edges["G"].to_numpy())
    j_cr = credit(df_fixed_edges["h"].to_numpy())
    ref_mask = df_fixed_edges["H"].to_numpy() == 1
    proxy_audit = {
        "n_fixed_queries": int(ref_mask.sum()),
        "n_fixed_edges": int(len(df_fixed_edges)),
        "opposing_hop_edges_fixed": opposing_hop_edges,
        "ref_graph_p_rate": float(g_cr[ref_mask].mean()),
        "ref_proxy_j_rate": float(j_cr[ref_mask].mean()),
        "ref_exact_agreement_rate": float(np.mean(g_cr[ref_mask] == j_cr[ref_mask])),
        "all_edges_exact_agreement_rate": float(np.mean(g_cr == j_cr)),
        "all_edges_credit_corr": float(np.corrcoef(g_cr, j_cr)[0, 1]) if np.std(j_cr) > 1e-12 else 0.0,
        "ref_signed_err": float((g_cr[ref_mask] - j_cr[ref_mask]).mean()),
        "ref_abs_err": float(np.abs(g_cr[ref_mask] - j_cr[ref_mask]).mean()),
    }
    if not args.only_edit_radius:
        (OUT_DIR / "proxy_audit.json").write_text(json.dumps(proxy_audit, indent=2), encoding="utf-8")

    # Eq. 17 Global Exact Minimum Reversal Edit Radius (on df_fixed_edges, matching radius.py)
    _, i_rad = np.unique((df_fixed_edges["sid"] + "_" + df_fixed_edges["i"].astype(str)).to_numpy(), return_inverse=True)
    _, j_rad = np.unique((df_fixed_edges["sid"] + "_" + df_fixed_edges["b"].astype(str)).to_numpy(), return_inverse=True)
    assert int(i_rad.max()) + 1 == N_kept
    edit_vec = (1 - df_fixed_edges["H"].to_numpy()).astype(np.float64)
    v_rad = np.rint(2.0 * (credit(df_fixed_edges["One"].to_numpy()) - credit(df_fixed_edges["G"].to_numpy()))).astype(int)
    T0_double = int(v_rad[edit_vec == 0].sum())

    M_rad = len(i_rad)
    def inc_mat(grp: np.ndarray) -> csr_matrix:
        return csr_matrix((np.ones(M_rad), (grp, np.arange(M_rad))))

    A_rad = vstack([inc_mat(i_rad), inc_mat(j_rad), csr_matrix([edit_vec, v_rad])])

    def solve_radius_milp(obj_c: np.ndarray, cap: float = N_kept, thr_lo: float = -np.inf, thr_hi: float = N_kept * 2) -> dict[str, Any]:
        lb = np.r_[np.ones(N_kept), np.zeros(int(j_rad.max()) + 1), -np.inf, thr_lo]
        ub = np.r_[np.ones(A_rad.shape[0] - 2), cap, thr_hi]
        res = milp(obj_c, integrality=1, bounds=Bounds(0, 1), constraints=LinearConstraint(A_rad, lb, ub), options={"mip_rel_gap": 0.0, "threads": 1})
        if not res.success:
            return {"feasible": False, "message": str(res.message)}
        assert res.mip_gap == 0.0
        b = np.rint(res.x).astype(int)
        assert ((A_rad @ b >= lb - 1e-8) & (A_rad @ b <= ub + 1e-8)).all()
        return {
            "feasible": True,
            "changes": int(edit_vec @ b),
            "doubleCredit": int(v_rad @ b),
            "netCredit": float((v_rad @ b) / 2.0),
            "objective": float(res.fun),
            "dual": float(res.mip_dual_bound),
        }

    # Greedy Eq. (16) per-row max loss bound (aligned by row index i_rad)
    ref_mask_rad = edit_vec == 0
    order_ref = np.argsort(i_rad[ref_mask_rad])
    assert np.array_equal(i_rad[ref_mask_rad][order_ref], np.arange(N_kept))
    row_ref_v = v_rad[ref_mask_rad][order_ref]
    row_min_v = np.array([v_rad[i_rad == r].min() for r in range(N_kept)])
    assert np.all(row_ref_v >= row_min_v)
    d_losses = np.sort((row_ref_v - row_min_v) / 2.0)[::-1]
    if T0_double > 0:
        strict_hits = np.flatnonzero(np.cumsum(d_losses) > T0_double / 2.0 + 1e-12)
        greedy_k_rev = int(strict_hits[0] + 1) if strict_hits.size else N_kept + 1
    else:
        greedy_k_rev = 0

    radius_out: dict[str, Any] = {
        "N": N_kept,
        "T0_double": T0_double,
        "T0_net": T0_double / 2.0,
        "greedy_eq17_strict_reversal_min_k_if_positive": greedy_k_rev,
    }
    if T0_double > 0:
        r0 = solve_radius_milp(edit_vec, thr_hi=0)
        r_m1 = solve_radius_milp(edit_vec, thr_hi=-1)
        radius_out["threshold_tie_le_0"] = r0
        radius_out["threshold_strict_rev_le_m1"] = r_m1
        caps = sorted({
            0, 10, 20, 30, 40, 50, 75, 100, 150, 250, N_kept,
            *[max(0, r["changes"] + d) for r in (r0, r_m1) if r.get("feasible") for d in (-1, 0)],
        })
        radius_out["budgets"] = {str(cap): solve_radius_milp(v_rad.astype(float), cap=cap) for cap in caps}
    else:
        # Fallback if lead flipped sign
        r0 = solve_radius_milp(edit_vec, thr_lo=0)
        rp1 = solve_radius_milp(edit_vec, thr_lo=1)
        radius_out["threshold_tie_ge_0"] = r0
        radius_out["threshold_strict_rev_ge_1"] = rp1
    (OUT_DIR / "edit_radius.json").write_text(json.dumps(radius_out, indent=2), encoding="utf-8")
    if args.only_edit_radius:
        print(json.dumps(radius_out, indent=2))
        return

    # =========================================================================
    # 5. Table 7 Contrasts + Fixed vs Open-Membership MILP Bounds (1%-5% Slack)
    # =========================================================================
    contrast_defs = [
        ("One hop - G", "One", "G"),
        ("Sym - G", "Sym", "G"),
        ("PPR - G", "PPR", "G"),
        ("Rec - G", "Rec", "G"),
        ("Dense - G", "Dense", "G"),
        ("Hybrid - G", "Hybrid", "G"),
        ("Hybrid - Dense", "Hybrid", "Dense"),
    ]

    # Pre-solve exact MILP bounds by scope, mode, slack, metric (matching r2/bounds.py)
    metrics_bounds = ["G", "One", "Sym", "PPR", "Rec", "Dense", "Hybrid", "Hybrid-Dense"]

    def run_bounds(scope_name: str, sub_df: pd.DataFrame, tasks_grid: list[tuple[str, str]]) -> list[dict[str, Any]]:
        agg: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for mode, s in tasks_grid:
            for gname in metrics_bounds:
                for side in ("min", "max"):
                    agg[(mode, s, gname, side)] = {
                        "scope": scope_name,
                        "mode": mode,
                        "slack": s,
                        "goal": gname,
                        "side": side,
                        "K": 0,
                        "score": 0.0,
                        "bound": 0.0,
                        "timeouts": 0,
                        "max_gap": 0.0,
                    }

        for sid, g_df in sub_df.groupby("sid", sort=False):
            g_df = g_df.reset_index(drop=True)
            _, i_loc = np.unique(g_df["i"].to_numpy(), return_inverse=True)
            _, j_loc = np.unique(g_df["b"].to_numpy(), return_inverse=True)
            ref_m = g_df["H"].to_numpy() == 1
            K = int(ref_m.sum())
            h_v = g_df["h"].to_numpy()
            c_v = g_df["c"].to_numpy()
            C0 = float(c_v[ref_m].sum())
            B0 = float(abs(h_v[ref_m].sum()))
            S_v = float(np.abs(h_v[ref_m]).sum())

            base_cols = ["G", "One", "Sym", "PPR", "Rec", "Dense", "Hybrid"]
            raw = g_df[base_cols].to_numpy()
            y_int = (raw > TIE_TOL).astype(int) * 2 + (np.abs(raw) <= TIE_TOL).astype(int)
            # Differences vs G for One..Hybrid, plus Hybrid - Dense
            cols_y = {
                "G": y_int[:, 0],
                "One": y_int[:, 1] - y_int[:, 0],
                "Sym": y_int[:, 2] - y_int[:, 0],
                "PPR": y_int[:, 3] - y_int[:, 0],
                "Rec": y_int[:, 4] - y_int[:, 0],
                "Dense": y_int[:, 5] - y_int[:, 0],
                "Hybrid": y_int[:, 6] - y_int[:, 0],
                "Hybrid-Dense": y_int[:, 6] - y_int[:, 5],
            }

            for mode, s in tasks_grid:
                eps = 1e-6 * K if s == "epsilon" else 0.0
                sl = int(s) / 100.0 if s.isnumeric() else 0.0
                C_cap = C0 * (1.0 + sl) + eps if mode in ("cost", "both") else np.inf
                B_cap = B0 + S_v * sl + eps if mode in ("mean", "both") else np.inf

                for gname in metrics_bounds:
                    x_vec = cols_y[gname]
                    for side, sign in (("min", 1), ("max", -1)):
                        opt = milp_cluster_solver(i_loc, j_loc, K, c_v, h_v, C_cap, B_cap, sign * x_vec)
                        assert opt.status in (0, 1), f"MILP failed: {sid} {scope_name} {mode} {s} {gname} {opt.message}"
                        w = ref_m if opt.x is None else (opt.x > 0.5)
                        assert int(w.sum()) == K
                        assert len(set(i_loc[w])) == K and len(set(j_loc[w])) == K
                        assert abs(float(h_v[w].sum())) <= B_cap + 1e-8
                        assert float(c_v[w].sum()) <= C_cap + 1e-8
                        sc = float(x_vec[w].sum()) / 2.0
                        bd = float(opt.mip_dual_bound * sign / 2.0) if opt.mip_dual_bound is not None else float(-sign * K)
                        rec = agg[(mode, s, gname, side)]
                        rec["K"] += K
                        rec["score"] += sc
                        rec["bound"] += bd
                        rec["timeouts"] += int(opt.status != 0)
                        rec["max_gap"] = max(rec["max_gap"], float(opt.mip_gap))

        out_list = list(agg.values())
        for r in out_list:
            r["rate"] = r["score"] / r["K"]
            r["bound_rate"] = r["bound"] / r["K"]
        return out_list

    # Fixed grid + Open grid
    grid_list = [("free", "free")] + [
        (mode, s)
        for mode in ("cost", "mean", "both")
        for s in ("zero", "epsilon", "1", "2", "3", "4", "5")
    ]
    print("Solving Fixed-row MILP bounds across 232 clusters...", flush=True)
    fixed_bounds = run_bounds("fixed", df_fixed_edges, grid_list)
    print("Solving Open-membership MILP bounds across 232 clusters...", flush=True)
    open_bounds = run_bounds("open", df_edges, grid_list)
    all_bounds = fixed_bounds + open_bounds
    write_csv(OUT_DIR / "milp_bounds.csv", all_bounds)

    max_timeouts = max(r["timeouts"] for r in all_bounds)
    print(f"MILP complete: max timeouts across any cell = {max_timeouts}", flush=True)
    assert max_timeouts == 0, f"Detected {max_timeouts} MILP timeouts!"

    # Assemble Table 7 (Fixed rows: Reference H, Calipers only, Both limits epsilon)
    b_map = {(r["scope"], r["mode"], r["slack"], r["goal"], r["side"]): r["rate"] for r in all_bounds}
    table7_rows = []
    for cname, m1, m2 in contrast_defs:
        gkey = "One" if cname == "One hop - G" else ("Hybrid-Dense" if cname == "Hybrid - Dense" else m1)
        ref_val = float(
            (credit(df_fixed_edges.loc[ref_mask, m1].to_numpy()) - credit(df_fixed_edges.loc[ref_mask, m2].to_numpy())).mean()
        )
        table7_rows.append({
            "Contrast": cname,
            "Reference": ref_val,
            "Calipers_lo": b_map[("fixed", "free", "free", gkey, "min")],
            "Calipers_hi": b_map[("fixed", "free", "free", gkey, "max")],
            "Both_eps_lo": b_map[("fixed", "both", "epsilon", gkey, "min")],
            "Both_eps_hi": b_map[("fixed", "both", "epsilon", gkey, "max")],
        })
    write_csv(OUT_DIR / "table7_contrasts.csv", table7_rows)
    write_csv(OUT_DIR / "per_meeting_stats.csv", per_meeting_meta)

    scale_summary = {
        "dataset": "QMSum (Specific queries with turn spans)",
        "G_total": len(meetings),
        "G_eff_retained": G_eff,
        "total_turns": sum(m["n_utt"] for m in meetings),
        "total_entities": total_entities,
        "mean_turns_per_meeting": float(np.mean([m["n_utt"] for m in meetings])),
        "total_queries": len(all_list_rows),
        "n_feasible_wp_queries": total_feasible_q_wp,
        "n_kept_reference": N_kept,
        "retention_rate": float(N_kept / len(all_list_rows)),
        "total_5obs_edges_all_q": total_raw_edges_5obs,
        "total_wp_edges_all_q": total_raw_edges_wp,
        "total_wp_edges_kept": int(len(df_fixed_edges)),
        "hops_active_counts": hops_counts,
        "shift_H_minus_D": {
            "mean": float(shift_inf["pooled_mean"]),
            "se_cr1": float(shift_inf["cr1_cluster_t"]["se"]),
            "ci95": shift_inf["cr1_cluster_t"]["ci95"],
            "p_cr1_t": float(shift_inf["cr1_cluster_t"]["p_two_sided"]),
            "p_flip": float(shift_inf["sign_flip_primary"]["p_two_sided_pooled"]),
        },
        "milp_max_timeouts": max_timeouts,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "scale_summary.json").write_text(json.dumps(scale_summary, indent=2), encoding="utf-8")

    print("\n=== TASK 1 (QMSum) SUMMARY ===")
    print(json.dumps(scale_summary, indent=2))
    print("\nTable 5:\n", pd.DataFrame(table5_rows).round(4).to_string(index=False))
    print("\nTable 6:\n", pd.DataFrame(table6_rows)[["Criterion", "N", "G_eff", "Edges", "Mean_delta", "Mean_abs_delta", "Graph_P", "Difference", "CI95_lo", "CI95_hi"]].round(4).to_string(index=False))
    print("\nTies (1e-12):\n", pd.DataFrame(tie_rows)[["stratum", "n", "changed", "D_net", "H_net", "shift", "D_disagree", "H_disagree"]].to_string(index=False))
    print("\nEdit Radius Eq.17:\n", json.dumps({k: v for k, v in radius_out.items() if k != "budgets"}, indent=2))
    print("\nTable 7:\n", pd.DataFrame(table7_rows).round(4).to_string(index=False))
    print("\nBoth 1%-5% Slack (One - G):")
    df_b = pd.DataFrame(all_bounds)
    print(df_b[(df_b["mode"] == "both") & (df_b["goal"] == "One") & (df_b["slack"].isin(["zero", "epsilon", "1", "2", "3", "4", "5"]))].pivot(index=["scope", "slack"], columns="side", values=["score", "rate"]).round(4).to_string())


if __name__ == "__main__":
    main()
