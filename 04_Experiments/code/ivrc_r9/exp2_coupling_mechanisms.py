"""Experiment 2 (r9): Legacy Confirmatory Re-Audit, Unified Common-Pool Mechanistic
Decomposition, Frequency-Invariant Rewiring Coupling Experiment, and Parameter Sensitivity.

Read-only on frozen code/outputs/confirm_results.json (seeds 10000-10149).
All new simulations run on fresh disjoint confirmatory seeds [20000, 20149].
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ivrc.config import GenConfig
from ivrc.generator import Probe, Stream, make_stream
from ivrc_r9.operators import (
    ALL_GRAPH_OPERATORS,
    bfs_distances_from_trace,
    build_cooccurrence_matrix,
    build_trace_vector,
    compute_operator,
    eligible_mask,
    select_topk,
)

KAPPA_GRID = (0.0, 0.10, 0.25, 0.40, 0.50, 0.65, 0.75, 0.90, 1.0)
WINDOW = 10
GAMMA = 0.9
BETA = 0.8
H_TRACE = 50
H_REF = 20
K_BUDGET = 5
L_DEPTH = 3
LAM = 0.85
PPR_ALPHA = 0.85
FAR_FRAC = 0.7


# ---------------------------------------------------------------------------
# Part 2A: Exact read-only re-audit of frozen confirm_results.json (10000-10149)
# ---------------------------------------------------------------------------
def audit_frozen_confirm(confirm_path: Path) -> dict:
    raw = json.loads(confirm_path.read_text(encoding="utf-8"))
    conds = ("NULL", "K025", "K050", "K075", "SIGNAL+", "DECOY")
    methods = ("mechanism", "ppr", "one_hop", "ppmi_svd", "frequency",
               "recency", "bm25", "random", "oracle")

    table_all = {}
    for m in methods:
        table_all[m] = {}
        for c in conds:
            vals = [r["far_rec@k"] for r in raw["conditions"][c][m]
                    if r["far_rec@k"] is not None
                    and not np.isnan(r["far_rec@k"])]
            arr = np.array(vals, dtype=float)
            table_all[m][c] = {
                "n": len(arr),
                "mean": float(arr.mean()),
                "se": float(arr.std(ddof=1) / np.sqrt(len(arr))),
            }

    # Build aligned per-seed matrix (150 x 5) for kappa = [0, .25, .50, .75, 1.0]
    k_conds = ("NULL", "K025", "K050", "K075", "SIGNAL+")
    Y_mech = np.column_stack([
        [r["far_rec@k"] for r in raw["conditions"][c]["mechanism"]]
        for c in k_conds
    ])
    Y_ppr = np.column_stack([
        [r["far_rec@k"] for r in raw["conditions"][c]["ppr"]]
        for c in k_conds
    ])

    rng = np.random.default_rng(20261130)
    n_seeds = Y_mech.shape[0]
    n_boot = 10000
    boot_idx = rng.integers(0, n_seeds, size=(n_boot, n_seeds))

    def paired_ci(diff_arr: np.ndarray) -> dict:
        boot_means = diff_arr[boot_idx].mean(axis=1)
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        stat, pval = wilcoxon(diff_arr, alternative="two-sided", zero_method="wilcox")
        return {
            "mean_diff": float(diff_arr.mean()),
            "ci95": [float(lo), float(hi)],
            "wilcoxon_p": float(pval),
        }

    # Non-parametric adjacent contrasts establishing non-monotonicity (no 1-df quadratic needed!)
    adjacent = {
        "K050_minus_K025": paired_ci(Y_mech[:, 2] - Y_mech[:, 1]),
        "K050_minus_K075": paired_ci(Y_mech[:, 2] - Y_mech[:, 3]),
        "K075_minus_SIGNAL+": paired_ci(Y_mech[:, 3] - Y_mech[:, 4]),
        "K025_minus_SIGNAL+": paired_ci(Y_mech[:, 1] - Y_mech[:, 4]),
    }

    # Mechanism - PPR across all four kappa > 0 levels
    mech_vs_ppr = {
        c: paired_ci(Y_mech[:, i] - Y_ppr[:, i])
        for i, c in enumerate(k_conds) if i >= 1
    }

    # Exact hat-matrix leverages (fixing r8's false leverage claim!)
    k5 = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    X5 = np.column_stack([np.ones(5), k5, k5 ** 2])
    H5 = X5 @ np.linalg.inv(X5.T @ X5) @ X5.T
    k4 = np.array([0.25, 0.50, 0.75, 1.0])
    X4 = np.column_stack([np.ones(4), k4, k4 ** 2])
    H4 = X4 @ np.linalg.inv(X4.T @ X4) @ X4.T

    # Per-stream empirical argmax_kappa over kappa > 0 AND restricted concave-only vertices
    argmax_counts = {str(kv): 0 for kv in k4}
    concave_vertices = []
    n_concave = 0
    for i in range(n_seeds):
        y4 = Y_mech[i, 1:]
        best_idx = int(np.argmax(y4))
        argmax_counts[str(k4[best_idx])] += 1
        coef = np.polyfit(k4, y4, 2)  # [b2, b1, b0]
        if coef[0] < 0:
            n_concave += 1
            concave_vertices.append(float(-coef[1] / (2.0 * coef[0])))

    cv_arr = np.array(concave_vertices)
    in_unit = cv_arr[(cv_arr >= 0.0) & (cv_arr <= 1.0)]

    return {
        "n_seeds": n_seeds,
        "all_9_methods": table_all,
        "adjacent_contrasts_mech": adjacent,
        "mech_minus_ppr_all_kappa": mech_vs_ppr,
        "leverage_5pt": [round(float(v), 6) for v in np.diag(H5)],
        "leverage_4pt": [round(float(v), 6) for v in np.diag(H4)],
        "per_stream_argmax_kpos": argmax_counts,
        "per_stream_4pt_concave_count": n_concave,
        "per_stream_4pt_concave_median": float(np.median(cv_arr)),
        "per_stream_4pt_concave_iqr": [float(np.percentile(cv_arr, 25)), float(np.percentile(cv_arr, 75))],
        "per_stream_4pt_concave_p95": [float(np.percentile(cv_arr, 2.5)), float(np.percentile(cv_arr, 97.5))],
        "per_stream_4pt_concave_in_0_1_count": int(len(in_unit)),
    }


# ---------------------------------------------------------------------------
# Part 2B & 2C Helpers: Evaluate stream on unified common pool with diagnostics
# ---------------------------------------------------------------------------
def evaluate_stream_common_pool(stream: Stream, *, L: int = L_DEPTH, lam: float = LAM,
                                alpha: float = PPR_ALPHA,
                                include_ppmi: bool = False,
                                only_ops: tuple[str, ...] | None = None,
                                seed: int = 0) -> dict:
    if only_ops is not None:
        ops = list(only_ops)
    else:
        ops = list(ALL_GRAPH_OPERATORS) + (["ppmi_svd"] if include_ppmi else [])
    rec_acc = {op: [] for op in ops}
    compute_extra = only_ops is None
    if compute_extra:
        rec_acc["frequency"] = []
        rec_acc["random"] = []
        rec_acc["oracle"] = []

    reach_L_list = []
    cond_top5 = {op: [] for op in ("mechanism_p", "sym_diff", "recv_norm_p", "ppr", "one_step_p") if op in ops}
    bridge_frac_top5 = {op: [] for op in ("mechanism_p", "recv_norm_p", "ppr") if op in ops}
    prefix_nodes_list = []
    elig_count_list = []
    jacc_mech_ppr = []
    spear_mech_ppr = []

    rng = np.random.default_rng(seed * 97 + 13)
    far_thresh = FAR_FRAC * stream.T

    for pr in stream.probes:
        far_targets = [a for a, d in pr.distances.items() if d > far_thresh]
        if not far_targets:
            continue
        t = pr.t
        nodes, idx, W = build_cooccurrence_matrix(stream.items, t, WINDOW, GAMMA)
        o, last = build_trace_vector(stream.items, t, nodes, idx, H_TRACE, BETA)
        elig = eligible_mask(nodes, last, t, H_TRACE, H_REF)
        prefix_nodes_list.append(len(nodes))
        elig_count_list.append(int(elig.sum()))

        far_elig = [a for a in far_targets if a in idx and elig[idx[a]]]
        reachable_far = []
        if compute_extra:
            bfs = bfs_distances_from_trace(W, o)
            reachable_far = [a for a in far_elig if 0 < bfs[idx[a]] <= L]
            reach_L_list.append(len(reachable_far) / len(far_targets))

        # Score requested graph operators
        op_scores = {}
        op_top5 = {}
        for op in ops:
            sc = compute_operator(op, W, o, L=L, lam=lam, alpha=alpha)
            op_scores[op] = sc
            top = select_topk(sc, nodes, elig, K_BUDGET, tie_mode="randomized", rng=rng)
            op_top5[op] = top
            top_set = set(top)
            rec_acc[op].append(len(top_set & set(far_targets)) / len(far_targets))
            if op in cond_top5 and reachable_far:
                cond_top5[op].append(len(top_set & set(reachable_far)) / len(reachable_far))
            if op in bridge_frac_top5 and top:
                bridge_frac_top5[op].append(sum(1 for tok in top if tok >= 1000) / len(top))

        if compute_extra and "mechanism_p" in op_scores and "ppr" in op_scores:
            if elig.sum() >= 5:
                sm = op_scores["mechanism_p"][elig]
                sp = op_scores["ppr"][elig]
                if np.std(sm) > 0 and np.std(sp) > 0:
                    rho, _ = spearmanr(sm, sp)
                    if np.isfinite(rho):
                        spear_mech_ppr.append(float(rho))
            s1, s2 = set(op_top5["mechanism_p"]), set(op_top5["ppr"])
            union = len(s1 | s2)
            if union > 0:
                jacc_mech_ppr.append(len(s1 & s2) / union)

        if compute_extra:
            counts = np.bincount(stream.items[:t], minlength=max(nodes) + 1)
            cnt_vec = np.array([float(counts[tok]) for tok in nodes], dtype=float)
            top_freq = set(select_topk(cnt_vec, nodes, elig, K_BUDGET, tie_mode="randomized", rng=rng))
            rec_acc["frequency"].append(len(top_freq & set(far_targets)) / len(far_targets))

            elig_nodes = [nodes[i] for i in range(len(nodes)) if elig[i]]
            if elig_nodes:
                pick = rng.choice(elig_nodes, size=min(K_BUDGET, len(elig_nodes)), replace=False)
                rec_acc["random"].append(len(set(int(x) for x in pick) & set(far_targets)) / len(far_targets))
            else:
                rec_acc["random"].append(0.0)

            rec_acc["oracle"].append(min(K_BUDGET, len(far_elig)) / len(far_targets))

    def _mean(xs: list[float]) -> float | None:
        return float(np.mean(xs)) if xs else None

    return {
        "far_recall": {k: _mean(v) for k, v in rec_acc.items()},
        "reach_L": _mean(reach_L_list),
        "cond_top5": {k: _mean(v) for k, v in cond_top5.items()},
        "bridge_frac_top5": {k: _mean(v) for k, v in bridge_frac_top5.items()},
        "mean_prefix_nodes": _mean(prefix_nodes_list),
        "mean_eligible": _mean(elig_count_list),
        "jacc_mech_ppr": _mean(jacc_mech_ppr),
        "spearman_mech_ppr": _mean(spear_mech_ppr),
    }


# ---------------------------------------------------------------------------
# Part 2C: Vocabulary- & Frequency-Invariant Rewiring Stream Generator
# ---------------------------------------------------------------------------
def make_freq_invariant_stream(seed: int, kappa: float, *,
                               bridge_hops: int = 2,
                               m_paths: int = 1) -> Stream:
    """Create a T=1000, N=80, 10-episode stream whose exact unigram frequency
    distribution and vocabulary (N=80, ZERO new bridge tokens!) are BIT-IDENTICAL
    across ALL kappa in [0, 1].

    How:
      1. Generate the base 10-episode dense stream (identical across kappa for fixed seed).
      2. Sample local & far truth edges (identical across kappa for fixed seed).
      3. For each non-local truth edge (a, b) bridged with probability kappa (using a
         fixed per-edge uniform draw u_e <= kappa so bridging is nested/monotone in kappa!):
         Pick m_paths distinct intermediate hub/bridge events u from middle episodes
         (never a or b) and SWAP existing occurrences of u into slots within window
         of a and within window of b's episode prefix (strictly preserving every token's
         exact global frequency count, keeping a's last occurrence > 0.7T from probe t,
         and never touching probe t's target identity!).
         - For bridge_hops=2: u placed near a AND near b (before probe t) -> a - u - b (2 hops).
         - For bridge_hops=3: u1 placed near a, (u1, u2) co-occur in mid-stream, u2 placed
           near b (before probe t) -> a - u1 - u2 - b (true 3-hop bridge!).
    """
    rng = np.random.default_rng(seed)
    T, n, w, n_ep = 1000, 80, WINDOW, 10
    ep_len = T // n_ep
    ev = list(range(n))
    rng.shuffle(ev)
    groups = [ev[i::n_ep] for i in range(n_ep)]
    items = np.empty(T, dtype=np.int64)
    for ep, grp in enumerate(groups):
        seq = rng.choice(grp, size=ep_len, replace=True).astype(np.int64)
        seq[:len(grp)] = np.array(grp, dtype=np.int64)
        rng.shuffle(seq)
        items[ep * ep_len:(ep + 1) * ep_len] = seq

    base_counts = np.bincount(items, minlength=n)
    occ = {}
    for p, tok in enumerate(items):
        occ.setdefault(int(tok), []).append(p)
    pos = [occ[e][0] for e in range(n)]
    ep_of = {e: ep for ep, g in enumerate(groups) for e in g}

    # Sample truth edges identically across kappa for this seed
    local_pairs = []
    for g in groups:
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g[i], g[j]
                d = min(abs(pa - pb) for pa in occ[a][:5] for pb in occ[b][:5])
                if d <= w:
                    local_pairs.append((a, b) if pos[a] < pos[b] else (b, a))
    far_thresh = FAR_FRAC * T
    far_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = (i, j) if pos[i] < pos[j] else (j, i)
            if pos[b] - pos[a] > far_thresh:
                far_pairs.append((a, b))

    target_edges = int(round(1.2 * n))
    n_local = min(len(local_pairs), int(round(0.15 * target_edges)))
    n_far = min(len(far_pairs), target_edges - n_local)
    edges = []
    if n_local:
        for idx_k in rng.choice(len(local_pairs), size=n_local, replace=False):
            edges.append(local_pairs[int(idx_k)])
    if n_far:
        for idx_k in rng.choice(len(far_pairs), size=n_far, replace=False):
            edges.append(far_pairs[int(idx_k)])
    edges = list(dict.fromkeys(edges))

    # Fix probes BEFORE rewiring so probe times and far targets are strictly identical across kappa!
    pre_by_event: dict[int, list[int]] = {}
    for a, b in edges:
        pre_by_event.setdefault(b, []).append(a)
    probes_spec = []
    protected_positions: set[int] = set()
    far_target_ids: set[int] = set()
    for b, preds in sorted(pre_by_event.items()):
        # Choose late occurrence of b (in its episode) so far predecessors are >0.7T away
        for t in occ[b]:
            valid = []
            for a in preds:
                past = [p for p in occ[a] if p < t]
                if past:
                    dist = t - max(past)
                    valid.append((a, dist, max(past)))
            if valid:
                probes_spec.append((t, b, sorted(a for a, _, _ in valid)))
                protected_positions.add(t)
                for a, dist, lp in valid:
                    protected_positions.add(lp)
                    if dist > far_thresh:
                        far_target_ids.add(a)
                break

    # Pre-draw uniform U_e for each non-local edge so bridging is monotone in kappa
    edge_draws = [float(rng.random()) for _ in edges]
    mid_events = [e for e in range(n) if 2 <= ep_of[e] <= 7 and e not in far_target_ids]
    rng.shuffle(mid_events)

    # Helper: swap an occurrence of `tok` (from its home middle episode) to slot `dst`
    # WITHOUT moving any protected position or any far target!
    used_swaps: set[int] = set(protected_positions)

    def _find_free_near(anchor_pos: int, lo_bound: int, hi_bound: int) -> int | None:
        for delta in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
            q = anchor_pos + delta
            if lo_bound <= q < hi_bound and q not in used_swaps and int(items[q]) not in far_target_ids:
                return q
        return None

    def _find_donor(tok: int, lo_ep: int, hi_ep: int) -> int | None:
        for p in range(lo_ep, hi_ep):
            if int(items[p]) == tok and p not in used_swaps:
                return p
        return None

    bridged = []
    mid_cursor = 0
    for (a, b), u_draw in zip(edges, edge_draws):
        if abs(pos[b] - pos[a]) <= w or u_draw > kappa:
            continue
        # Find probe time t for b
        t_b = next((t for t, bb, _ in probes_spec if bb == b), None)
        if t_b is None:
            continue
        # Anchor near a (its last occurrence < t_b) and near trace just before t_b (within h=50)
        a_pos = max(p for p in occ[a] if p < t_b)
        trace_anchor_pos = max(1, t_b - 5)  # inside recent trace o_t!

        paths_added = 0
        for _ in range(m_paths):
            if bridge_hops == 2:
                # Pick a mid-episode bridge token u with >= 2 free occurrences
                u_tok = None
                for _try in range(len(mid_events)):
                    cand = mid_events[mid_cursor % len(mid_events)]
                    mid_cursor += 1
                    if cand in (a, b):
                        continue
                    d1 = _find_donor(cand, 200, 800)
                    if d1 is not None:
                        used_swaps.add(d1)
                        d2 = _find_donor(cand, 200, 800)
                        used_swaps.remove(d1)
                        if d2 is not None:
                            u_tok = cand
                            break
                if u_tok is None:
                    break
                dst_a = _find_free_near(a_pos, max(0, a_pos - w), min(t_b - H_TRACE, a_pos + w + 1))
                dst_t = _find_free_near(trace_anchor_pos, max(a_pos + w + 1, t_b - H_TRACE + 2), t_b)
                if dst_a is None or dst_t is None:
                    continue
                d1 = _find_donor(u_tok, 200, 800)
                used_swaps.add(d1)
                d2 = _find_donor(u_tok, 200, 800)
                if d1 is None or d2 is None:
                    if d1 is not None:
                        used_swaps.remove(d1)
                    continue
                used_swaps.update({d1, d2, dst_a, dst_t})
                # Perform exact frequency-preserving swaps!
                items[d1], items[dst_a] = items[dst_a], items[d1]
                items[d2], items[dst_t] = items[dst_t], items[d2]
                paths_added += 1
            else:
                # True 3-hop bridge: a - u1 - u2 - trace_event
                u1 = mid_events[mid_cursor % len(mid_events)]
                u2 = mid_events[(mid_cursor + 1) % len(mid_events)]
                mid_cursor += 2
                if len({u1, u2, a, b}) < 4:
                    continue
                # Find a mid-stream pair spot (pos_m, pos_m+1) for u1-u2 co-occurrence
                pos_m = None
                for pm in range(300, 700, 3):
                    if (pm not in used_swaps and (pm + 1) not in used_swaps
                            and int(items[pm]) not in far_target_ids
                            and int(items[pm + 1]) not in far_target_ids):
                        pos_m = pm
                        break
                dst_a = _find_free_near(a_pos, max(0, a_pos - w), min(t_b - H_TRACE, a_pos + w + 1))
                dst_t = _find_free_near(trace_anchor_pos, max(a_pos + w + 1, t_b - H_TRACE + 2), t_b)
                if pos_m is None or dst_a is None or dst_t is None:
                    continue
                d1a = _find_donor(u1, 200, 800)
                if d1a is None:
                    continue
                used_swaps.add(d1a)
                d1m = _find_donor(u1, 200, 800)
                if d1m is None:
                    used_swaps.remove(d1a)
                    continue
                used_swaps.add(d1m)
                d2m = _find_donor(u2, 200, 800)
                if d2m is None:
                    used_swaps.difference_update({d1a, d1m})
                    continue
                used_swaps.add(d2m)
                d2t = _find_donor(u2, 200, 800)
                if d2t is None:
                    used_swaps.difference_update({d1a, d1m, d2m})
                    continue
                used_swaps.update({d2t, dst_a, pos_m, pos_m + 1, dst_t})
                items[d1a], items[dst_a] = items[dst_a], items[d1a]
                items[d1m], items[pos_m] = items[pos_m], items[d1m]
                items[d2m], items[pos_m + 1] = items[pos_m + 1], items[d2m]
                items[d2t], items[dst_t] = items[dst_t], items[d2t]
                paths_added += 1
        if paths_added > 0:
            bridged.append((a, b))

    # Strict invariant check: unigram counts BIT-IDENTICAL to base stream!
    assert np.array_equal(np.bincount(items, minlength=n), base_counts), "Frequency invariance violated!"

    # Rebuild occurrences & probes
    occ_new = {}
    for p, tok in enumerate(items):
        occ_new.setdefault(int(tok), []).append(p)
    probes = []
    for t, b, tgts in probes_spec:
        dists = {}
        for a in tgts:
            past = [p for p in occ_new.get(a, []) if p < t]
            if past:
                dists[a] = t - max(past)
        if dists:
            probes.append(Probe(t=t, future_event=b, targets=sorted(dists.keys()), distances=dists))

    return Stream(
        condition=f"REWIRE_k{kappa:.2f}_h{bridge_hops}_m{m_paths}",
        items=items, pos=pos, occurrences=occ_new,
        truth_edges=edges, bridged=bridged, decoys=[],
        vocab={e: f"event{e}" for e in range(n)},
        probes=probes, decoy_probes=[],
        meta={"seed": seed, "kappa": kappa, "bridge_hops": bridge_hops,
              "m_paths": m_paths, "n_events": n, "n_bridged": len(bridged)},
    )


def _aggregate_eval_list(evals: list[dict]) -> dict:
    ops = list(evals[0]["far_recall"].keys())
    out = {"far_recall": {}, "cond_top5": {}, "bridge_frac_top5": {}}
    for op in ops:
        vals = [e["far_recall"][op] for e in evals if e["far_recall"][op] is not None]
        arr = np.array(vals, dtype=float)
        out["far_recall"][op] = {
            "mean": float(arr.mean()),
            "se": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        }
    for key in ("reach_L", "mean_prefix_nodes", "mean_eligible", "jacc_mech_ppr", "spearman_mech_ppr"):
        vals = [e[key] for e in evals if e[key] is not None]
        arr = np.array(vals, dtype=float)
        out[key] = {
            "mean": float(arr.mean()) if len(arr) else None,
            "se": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        }
    for op in evals[0]["cond_top5"]:
        vals = [e["cond_top5"][op] for e in evals if e["cond_top5"][op] is not None]
        arr = np.array(vals, dtype=float)
        out["cond_top5"][op] = {
            "mean": float(arr.mean()) if len(arr) else None,
            "se": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        }
    for op in evals[0]["bridge_frac_top5"]:
        vals = [e["bridge_frac_top5"][op] for e in evals if e["bridge_frac_top5"][op] is not None]
        arr = np.array(vals, dtype=float)
        out["bridge_frac_top5"][op] = {
            "mean": float(arr.mean()) if len(arr) else None,
            "se": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        }
    return out


def run_exp2(out_dir: Path, confirm_path: Path, n_seeds: int = 100,
             seed_start: int = 20000) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(seed_start, seed_start + n_seeds))

    # 2A: Frozen confirm_results.json exact re-audit
    res_2a = audit_frozen_confirm(confirm_path)

    # 2B: Overwrite generator on unified common-pool protocol (9 kappa levels)
    ppmi_kappas = {0.0, 0.25, 0.50, 0.75, 1.0}
    res_2b = {}
    for kv in KAPPA_GRID:
        evals = []
        inc_ppmi = kv in ppmi_kappas
        for s in seeds:
            st = _make_overwrite_stream_kappa(s, kv)
            evals.append(evaluate_stream_common_pool(st, include_ppmi=inc_ppmi, seed=s))
        res_2b[f"{kv:.2f}"] = _aggregate_eval_list(evals)

    # 2C: Frequency- & vocabulary-invariant rewiring generator (9 kappa levels, 2-hop AND 3-hop)
    res_2c_2hop = {}
    for kv in KAPPA_GRID:
        evals = [evaluate_stream_common_pool(make_freq_invariant_stream(s, kv, bridge_hops=2, m_paths=1),
                                             include_ppmi=False, seed=s)
                 for s in seeds]
        res_2c_2hop[f"{kv:.2f}"] = _aggregate_eval_list(evals)

    # True 3-hop bridge comparison at kappa in {0.25, 0.50, 0.75, 1.0}
    res_2c_3hop = {}
    for kv in (0.25, 0.50, 0.75, 1.0):
        evals = [evaluate_stream_common_pool(make_freq_invariant_stream(s, kv, bridge_hops=3, m_paths=1),
                                             include_ppmi=False, seed=s)
                 for s in seeds]
        res_2c_3hop[f"{kv:.2f}"] = _aggregate_eval_list(evals)

    # 2D: Parameter sensitivity sweep (n=50 seeds, cached probe graphs for 50x speedup!)
    sens_seeds = seeds[:50]
    res_2d = {"L_sweep": {}, "lam_sweep": {}, "alpha_sweep": {}}
    stream_sets = {
        "ov_050": [_make_overwrite_stream_kappa(s, 0.50) for s in sens_seeds],
        "ov_100": [_make_overwrite_stream_kappa(s, 1.00) for s in sens_seeds],
        "rw_050": [make_freq_invariant_stream(s, 0.50, bridge_hops=2) for s in sens_seeds],
        "rw_100": [make_freq_invariant_stream(s, 1.00, bridge_hops=2) for s in sens_seeds],
    }

    def _cache_graphs(sts: list[Stream]) -> list[list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray, set[int]]]]:
        cached = []
        for st in sts:
            far_thresh = FAR_FRAC * st.T
            plist = []
            for pr in st.probes:
                ft = {a for a, d in pr.distances.items() if d > far_thresh}
                if not ft:
                    continue
                nodes, idx, W = build_cooccurrence_matrix(st.items, pr.t, WINDOW, GAMMA)
                o, last = build_trace_vector(st.items, pr.t, nodes, idx, H_TRACE, BETA)
                elig = eligible_mask(nodes, last, pr.t, H_TRACE, H_REF)
                plist.append((nodes, W, o, elig, ft))
            cached.append(plist)
        return cached

    def _eval_cached(cached, op: str, *, L: int = 3, lam: float = 0.85, alpha: float = 0.85) -> float:
        s_means = []
        for i, plist in enumerate(cached):
            rng = np.random.default_rng(i * 97 + 13)
            recs = []
            for nodes, W, o, elig, ft in plist:
                sc = compute_operator(op, W, o, L=L, lam=lam, alpha=alpha)
                top = set(select_topk(sc, nodes, elig, K_BUDGET, tie_mode="randomized", rng=rng))
                recs.append(len(top & ft) / len(ft))
            if recs:
                s_means.append(float(np.mean(recs)))
        return float(np.mean(s_means))

    cached_sets = {k: _cache_graphs(v) for k, v in stream_sets.items()}
    for L_val in (1, 2, 3, 4, 6):
        res_2d["L_sweep"][str(L_val)] = {
            "ov_050": _eval_cached(cached_sets["ov_050"], "mechanism_p", L=L_val, lam=0.85),
            "ov_100": _eval_cached(cached_sets["ov_100"], "mechanism_p", L=L_val, lam=0.85),
            "rw_050": _eval_cached(cached_sets["rw_050"], "mechanism_p", L=L_val, lam=0.85),
            "rw_100": _eval_cached(cached_sets["rw_100"], "mechanism_p", L=L_val, lam=0.85),
            "rw_050_recv": _eval_cached(cached_sets["rw_050"], "recv_norm_p", L=L_val, lam=0.85),
            "rw_100_recv": _eval_cached(cached_sets["rw_100"], "recv_norm_p", L=L_val, lam=0.85),
        }
    for lam_val in (0.3, 0.5, 0.7, 0.85, 1.0, 1.3):
        res_2d["lam_sweep"][f"{lam_val:.2f}"] = {
            "ov_050": _eval_cached(cached_sets["ov_050"], "mechanism_p", L=3, lam=lam_val),
            "ov_100": _eval_cached(cached_sets["ov_100"], "mechanism_p", L=3, lam=lam_val),
            "rw_050": _eval_cached(cached_sets["rw_050"], "mechanism_p", L=3, lam=lam_val),
            "rw_100": _eval_cached(cached_sets["rw_100"], "mechanism_p", L=3, lam=lam_val),
        }
    for a_val in (0.50, 0.70, 0.85, 0.95):
        res_2d["alpha_sweep"][f"{a_val:.2f}"] = {
            "ov_050_ppr": _eval_cached(cached_sets["ov_050"], "ppr", alpha=a_val),
            "ov_100_ppr": _eval_cached(cached_sets["ov_100"], "ppr", alpha=a_val),
            "rw_050_ppr": _eval_cached(cached_sets["rw_050"], "ppr", alpha=a_val),
            "rw_100_ppr": _eval_cached(cached_sets["rw_100"], "ppr", alpha=a_val),
        }

    result = {
        "experiment": "exp2_coupling_mechanisms_r9",
        "seed_range": [seed_start, seed_start + n_seeds - 1],
        "n_seeds": n_seeds,
        "exp2a_frozen_audit": res_2a,
        "exp2b_overwrite_common_pool": res_2b,
        "exp2c_freq_invariant_2hop": res_2c_2hop,
        "exp2c_freq_invariant_3hop": res_2c_3hop,
        "exp2d_sensitivity": res_2d,
    }
    (out_dir / "exp2_coupling_mechanisms.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def _make_overwrite_stream_kappa(seed: int, kappa: float) -> Stream:
    """Exact replica of ivrc.generator.make_stream for arbitrary kappa in [0, 1]
    without touching frozen code/ivrc/generator.py."""
    from ivrc.generator import BRIDGE_BASE, _episode_groups, _insert_bridge, _occurrences

    cfg = GenConfig(seed=seed, kappa=kappa, nu=0.0)
    rng = np.random.default_rng(seed)
    T, n, w = cfg.T, cfg.n_events, cfg.window
    n_ep = max(2, cfg.n_clusters)
    groups = _episode_groups(rng, n, n_ep)
    n_ep = len(groups)
    ep_len = T // n_ep
    T = ep_len * n_ep
    items = np.empty(T, dtype=np.int64)
    for ep, grp in enumerate(groups):
        seq = rng.choice(grp, size=ep_len, replace=True).astype(np.int64)
        seq[:len(grp)] = np.array(grp, dtype=np.int64)
        rng.shuffle(seq)
        items[ep * ep_len:(ep + 1) * ep_len] = seq
    occ = _occurrences(items)
    pos = [occ[e][0] for e in range(n)]
    ep_of = {e: ep for ep, g in enumerate(groups) for e in g}

    local_pairs = []
    for g in groups:
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g[i], g[j]
                d = min(abs(pa - pb) for pa in occ[a][:5] for pb in occ[b][:5])
                if d <= w:
                    local_pairs.append((a, b) if pos[a] < pos[b] else (b, a))
    far_thresh = cfg.far_frac * T
    far_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = (i, j) if pos[i] < pos[j] else (j, i)
            if pos[b] - pos[a] > far_thresh:
                far_pairs.append((a, b))

    target_edges = max(1, int(round(cfg.mean_out_degree * n)))
    n_local = min(len(local_pairs), int(round(cfg.rho * target_edges)))
    n_far = min(len(far_pairs), target_edges - n_local)
    edges = []
    if n_local:
        for k_i in rng.choice(len(local_pairs), size=n_local, replace=False):
            edges.append(local_pairs[int(k_i)])
    if n_far:
        for k_i in rng.choice(len(far_pairs), size=n_far, replace=False):
            edges.append(far_pairs[int(k_i)])
    edges = list(dict.fromkeys(edges))

    bridges = []
    used = set()
    next_bridge = BRIDGE_BASE
    for a, b in edges:
        if abs(pos[b] - pos[a]) <= w or rng.random() > kappa:
            continue
        ok, _mode, next_bridge, slots = _insert_bridge(items, occ, a, b, w, next_bridge, used)
        if ok:
            bridges.append((a, b))
            used.update(slots)
            occ = _occurrences(items)

    pre_by_event = {}
    for a, b in edges:
        pre_by_event.setdefault(b, []).append(a)
    probes = []
    for b, preds in sorted(pre_by_event.items()):
        for t in occ[b]:
            valid = [(a, t - max(p for p in occ[a] if p < t))
                     for a in preds if any(p < t for p in occ[a])]
            if valid:
                probes.append(Probe(t=t, future_event=b,
                                    targets=sorted(a for a, _ in valid),
                                    distances={a: d for a, d in valid}))
                break
    return Stream(condition=f"OV_k{kappa:.2f}", items=items, pos=pos, occurrences=occ,
                  truth_edges=edges, bridged=bridges, decoys=[],
                  vocab={tok: f"tok{tok}" for tok in occ},
                  probes=probes, decoy_probes=[], meta={"seed": seed, "kappa": kappa})


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out = root / "revision_2026-11-30" / "results"
    confirm = root / "code" / "outputs" / "confirm_results.json"
    res = run_exp2(out, confirm, n_seeds=100, seed_start=20000)

    print("=== EXP 2A (FROZEN 10000-10149 RE-AUDIT) ===")
    print("  Leverage 5pt:", res["exp2a_frozen_audit"]["leverage_5pt"])
    print("  Leverage 4pt:", res["exp2a_frozen_audit"]["leverage_4pt"])
    print("  Per-stream argmax (k>0):", res["exp2a_frozen_audit"]["per_stream_argmax_kpos"])
    for k, v in res["exp2a_frozen_audit"]["adjacent_contrasts_mech"].items():
        print(f"  Contrast {k:20s}: {v['mean_diff']:+.4f} CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] p={v['wilcoxon_p']:.2e}")

    print("\n=== EXP 2B (OVERWRITE COMMON-POOL, n=100) ===")
    for kv, d in res["exp2b_overwrite_common_pool"].items():
        fr = d["far_recall"]
        print(f"  k={kv}: mech={fr['mechanism_p']['mean']:.3f} sym={fr['sym_diff']['mean']:.3f} "
              f"recv={fr['recv_norm_p']['mean']:.3f} ppr={fr['ppr']['mean']:.3f} "
              f"1stepP={fr['one_step_p']['mean']:.3f} 1hopRaw={fr['one_hop_raw']['mean']:.3f} | "
              f"reach={d['reach_L']['mean']:.3f} cond5={d['cond_top5']['mechanism_p']['mean']} "
              f"nodes={d['mean_prefix_nodes']['mean']:.1f} brFrac={d['bridge_frac_top5']['mechanism_p']['mean']}")

    print("\n=== EXP 2C (FREQ-INVARIANT REWIRING 2-HOP, n=100) ===")
    for kv, d in res["exp2c_freq_invariant_2hop"].items():
        fr = d["far_recall"]
        print(f"  k={kv}: mech={fr['mechanism_p']['mean']:.3f} sym={fr['sym_diff']['mean']:.3f} "
              f"recv={fr['recv_norm_p']['mean']:.3f} ppr={fr['ppr']['mean']:.3f} "
              f"1stepP={fr['one_step_p']['mean']:.3f} | "
              f"reach={d['reach_L']['mean']:.3f} nodes={d['mean_prefix_nodes']['mean']:.1f}")

    print("\n=== EXP 2C (FREQ-INVARIANT REWIRING 3-HOP, n=100) ===")
    for kv, d in res["exp2c_freq_invariant_3hop"].items():
        fr = d["far_recall"]
        print(f"  k={kv}: mech={fr['mechanism_p']['mean']:.3f} sym={fr['sym_diff']['mean']:.3f} "
              f"recv={fr['recv_norm_p']['mean']:.3f} ppr={fr['ppr']['mean']:.3f} "
              f"1stepP={fr['one_step_p']['mean']:.3f} | reach={d['reach_L']['mean']:.3f}")
