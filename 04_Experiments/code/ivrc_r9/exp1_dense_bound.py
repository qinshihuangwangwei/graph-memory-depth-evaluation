"""Experiment 1 (r9): Dense-Graph Symmetry Bound, Local-Matching Insufficiency,
Continuous Perturbation Stability, and Single-Confound Sensitivity.

Runs on fresh confirmatory seeds [20000, 20199] (n=200) inside dense N=80, T=1000
multi-episode streams with |eligible| ~ 65-71 >> k=5, using identical hyperparameters
for audit and evaluation (window=10, gamma=0.9, beta=0.8, h=50, h_ref=20, k=5, L=3, lam=0.85).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ivrc_r9.operators import (
    ALL_GRAPH_OPERATORS,
    build_cooccurrence_matrix,
    build_trace_vector,
    compute_operator,
    eligible_mask,
    local_observables,
    select_topk,
    theorem3_bounds,
    walk_profile,
)

T_STREAM = 1000
N_BASE_EVENTS = 80
N_EPISODES = 10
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


def _make_background_stream(seed: int) -> tuple[np.ndarray, list[int]]:
    """Dense 10-episode background stream (T=1000, 74 background events;
    token IDs 74..79 reserved for controlled pair gadgets)."""
    rng = np.random.default_rng(seed)
    n_bg = 74
    ep_len = T_STREAM // N_EPISODES
    ev = list(range(n_bg))
    rng.shuffle(ev)
    groups = [ev[i::N_EPISODES] for i in range(N_EPISODES)]
    items = np.empty(T_STREAM, dtype=np.int64)
    for ep, grp in enumerate(groups):
        seq = rng.choice(grp, size=ep_len, replace=True).astype(np.int64)
        seq[:len(grp)] = np.array(grp, dtype=np.int64)
        rng.shuffle(seq)
        items[ep * ep_len:(ep + 1) * ep_len] = seq
    probe_t = T_STREAM - 1
    tr_toks: list[int] = []
    for pos in range(probe_t - 1, probe_t - H_TRACE, -1):
        tk = int(items[pos])
        if tk not in tr_toks:
            tr_toks.append(tk)
        if len(tr_toks) == 4:
            break
    return items, tr_toks


def _build_exact_auto_stream(seed: int, *, n_early: int = 3) -> dict:
    """Dense N=78, T=1000 stream with exact weighted-graph involution
    pi = (target decoy)(bridge_a bridge_b) fixing ALL background tokens and o_t.
    Both target (74) and decoy (75) are strictly far (last occ < 260, dist > 739 > 700),
    at BFS=2 from trace via dedicated bridges (76, 77), competing against ~70 eligible nodes.
    """
    items, tr_toks = _make_background_stream(seed)
    probe_t = T_STREAM - 1
    target, decoy, ba, bb = 74, 75, 76, 77

    # First (n_early - 1) palindromic 3-repeat far blocks, plus final single-pair block
    # so last[target] = 166 and last[decoy] = 164 (|dist_a - dist_b| = 2 exact!)
    for b_i in range(n_early):
        p = 45 + 60 * b_i
        pivot = int(items[p])
        if b_i < n_early - 1:
            ml = items[p - 16:p - 6].copy()
            items[p - 16:p - 6] = ml
            items[p - 6:p] = [bb, decoy, bb, decoy, bb, decoy]
            items[p] = pivot
            items[p + 1:p + 7] = [target, ba, target, ba, target, ba]
            items[p + 7:p + 17] = ml[::-1]
        else:
            ml = items[p - 12:p - 2].copy()
            items[p - 12:p - 2] = ml
            items[p - 2] = bb
            items[p - 1] = decoy
            items[p] = pivot
            items[p + 1] = target
            items[p + 2] = ba
            items[p + 3:p + 13] = ml[::-1]

    # Two clean palindromic mid-stream bridge blocks linking ba & bb to top-4 trace tokens
    for r in range(2):
        q = 420 + 60 * r
        t0, t1 = tr_toks[2 * r], tr_toks[2 * r + 1]
        items[q - 12:q + 13] = t0
        items[q - 6] = t1
        items[q + 6] = t1
        items[q - 2] = bb
        items[q + 2] = ba
        items[q - 1] = bb
        items[q + 1] = ba

    return {
        "items": items,
        "probe_t": probe_t,
        "target": target,
        "decoy": decoy,
        "bridge_a": ba,
        "bridge_b": bb,
        "trace_anchor": tr_toks[0],
        "swaps": [(ba, bb)],
    }


def _build_local5_fan_asymmetry_stream(seed: int) -> dict:
    """Empirical proof of Theorem 2 (Anderson 2-hop fan asymmetry):
    target and decoy match EXACTLY on all 5 local observables (frequency=7,
    |dist_a - dist_b| = 2 both > 700, exact equal degree, exact equal incident weight,
    exact BFS=2 from trace), while bridge_b (decoy's bridge) has higher fan-out via
    extra background co-occurrences in mid-stream episodes [600..850]."""
    base = _build_exact_auto_stream(seed, n_early=3)
    items = base["items"].copy()
    bb = base["bridge_b"]
    ta_set = set(int(x) for x in items[base["probe_t"] - H_TRACE:base["probe_t"]])
    placed = 0
    for q in range(600, 860, 25):
        sl = set(int(x) for x in items[q - WINDOW:q + WINDOW + 1])
        if not (sl & ta_set) and base["bridge_a"] not in sl:
            items[q] = bb
            placed += 1
            if placed >= 8:
                break
    base["items"] = items
    return base


def _build_single_confound_stream(seed: int, confound: str) -> dict:
    """Inject ONE controlled graph confound favoring target starting from EXACT-AUTO."""
    base = _build_exact_auto_stream(seed, n_early=3)
    items = base["items"].copy()
    target, ba, ta = base["target"], base["bridge_a"], base["trace_anchor"]

    if confound == "weight_bridge_plus":
        # One extra clean (bridge_a, trace_anchor) occurrence inside the q=420 ta-block
        # (raises W[ba, ta] without adding distracting mid-stream fan neighbors)
        items[423] = ba
    elif confound == "path_shorter":
        # Direct 1-hop link from trace_anchor to target at pos 175 (lag 9 <= 10 from target at 166,
        # lag 11 > 10 from decoy at 164 -> target gets BFS=1 while decoy stays BFS=2!)
        items[175] = ta
    elif confound == "freq_plus_1":
        # One extra far occurrence of (target, bridge_a) at pos 240 (dist=759 > 700)
        items[240] = target
        items[241] = ba
    elif confound == "degree_hub":
        # Place target in 2 extra far background positions (pos 235, 265 — dist > 730)
        # raising target's receiver degree & incident weight without adding bridge_a
        items[235] = target
        items[265] = target
    elif confound == "fan_2hop":
        return _build_local5_fan_asymmetry_stream(seed)
    else:
        raise ValueError(f"Unknown confound: {confound}")

    base["items"] = items
    return base


def _eval_pair(W: np.ndarray, o: np.ndarray, nodes: list[int], idx: dict[int, int],
               elig: np.ndarray, target: int, decoy: int, seed: int,
               k_eval_map: dict[str, int] | None = None) -> dict:
    ia, ib = idx[target], idx[decoy]
    out = {}
    for op in ALL_GRAPH_OPERATORS:
        sc = compute_operator(op, W, o, L=L_DEPTH, lam=LAM, alpha=PPR_ALPHA)
        sa, sb = float(sc[ia]), float(sc[ib])
        k_use = k_eval_map[op] if k_eval_map is not None else K_BUDGET
        rng = np.random.default_rng(seed * 13 + len(op))
        top_rand = set(select_topk(sc, nodes, elig, k_use, tie_mode="randomized", rng=rng))
        top_det = set(select_topk(sc, nodes, elig, k_use, tie_mode="deterministic_id"))
        rank_a = int(np.sum(elig & (sc > sa + 1e-12))) + 1
        rank_b = int(np.sum(elig & (sc > sb + 1e-12))) + 1
        out[op] = {
            "score_target": sa,
            "score_decoy": sb,
            "score_diff": sa - sb,
            "abs_diff": abs(sa - sb),
            "rank_target": rank_a,
            "rank_decoy": rank_b,
            "win": 1.0 if sa > sb + 1e-12 else (0.5 if abs(sa - sb) <= 1e-12 else 0.0),
            "delta_rand": float((target in top_rand) - (decoy in top_rand)),
            "delta_det": float((target in top_det) - (decoy in top_det)),
        }
    return out


def run_exp1(out_dir: Path, n_seeds: int = 200, seed_start: int = 20000) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(seed_start, seed_start + n_seeds))

    # --- 1A: EXACT-AUTO + Cutoff Tie-Breaking Dichotomy ---
    exact_acc = {op: {"max_abs_diff": 0.0, "ranks": [], "det_flips": 0, "rand_deltas": []}
                 for op in ALL_GRAPH_OPERATORS}
    elig_sizes, node_counts = [], []
    # Cache each seed's exact baseline cutoff k_cut per operator so 1B/1C/1D also evaluate
    # competitive boundary top-k_cut separation!
    base_k_cut: dict[int, dict[str, int]] = {}

    for s in seeds:
        st = _build_exact_auto_stream(s)
        nodes, idx, W = build_cooccurrence_matrix(st["items"], st["probe_t"], WINDOW, GAMMA)
        o, last = build_trace_vector(st["items"], st["probe_t"], nodes, idx, H_TRACE, BETA)
        elig = eligible_mask(nodes, last, st["probe_t"], H_TRACE, H_REF)
        elig_sizes.append(int(elig.sum()))
        node_counts.append(len(nodes))

        ia = idx[st["target"]]
        k_map = {}
        for op in ALL_GRAPH_OPERATORS:
            sc = compute_operator(op, W, o, L=L_DEPTH, lam=LAM, alpha=PPR_ALPHA)
            sa = float(sc[ia])
            m_strict = int(np.sum(elig & (sc > sa + 1e-12)))
            k_map[op] = m_strict + 1  # exact cutoff straddling (target, decoy)
        base_k_cut[s] = k_map

        res = _eval_pair(W, o, nodes, idx, elig, st["target"], st["decoy"], s, k_eval_map=k_map)
        for op, r in res.items():
            ea = exact_acc[op]
            ea["max_abs_diff"] = max(ea["max_abs_diff"], r["abs_diff"])
            ea["ranks"].append(r["rank_target"])
            if r["delta_det"] != 0.0:
                ea["det_flips"] += 1
            ea["rand_deltas"].append(r["delta_rand"])

    summary_1a = {
        "n_seeds": n_seeds,
        "seed_range": [seed_start, seed_start + n_seeds - 1],
        "mean_nodes": float(np.mean(node_counts)),
        "mean_eligible": float(np.mean(elig_sizes)),
        "min_eligible": int(np.min(elig_sizes)),
        "operators": {
            op: {
                "max_abs_score_diff": exact_acc[op]["max_abs_diff"],
                "mean_rank": float(np.mean(exact_acc[op]["ranks"])),
                "cutoff_det_flip_rate": exact_acc[op]["det_flips"] / n_seeds,
                "cutoff_rand_mean_delta": float(np.mean(exact_acc[op]["rand_deltas"])),
                "cutoff_rand_se_delta": float(np.std(exact_acc[op]["rand_deltas"], ddof=1) / np.sqrt(n_seeds)),
            }
            for op in ALL_GRAPH_OPERATORS
        },
    }

    # --- 1B: LOCAL-5-MATCH (Empirical proof of Theorem 2) ---
    local5_pass = 0
    local5_acc = {op: {"wins": [], "deltas_cut": [], "ratios": [], "rank_gains": []}
                  for op in ALL_GRAPH_OPERATORS}
    walk_l1_diffs = []
    for s in seeds:
        st = _build_local5_fan_asymmetry_stream(s)
        nodes, idx, W = build_cooccurrence_matrix(st["items"], st["probe_t"], WINDOW, GAMMA)
        o, last = build_trace_vector(st["items"], st["probe_t"], nodes, idx, H_TRACE, BETA)
        elig = eligible_mask(nodes, last, st["probe_t"], H_TRACE, H_REF)
        oa = local_observables(st["items"], st["probe_t"], nodes, idx, W, o, last, st["target"])
        ob = local_observables(st["items"], st["probe_t"], nodes, idx, W, o, last, st["decoy"])
        passed = (
            oa["frequency"] == ob["frequency"]
            and abs(oa["distance"] - ob["distance"]) <= 2
            and oa["distance"] > FAR_FRAC * T_STREAM
            and ob["distance"] > FAR_FRAC * T_STREAM
            and oa["degree"] == ob["degree"]
            and abs(oa["weight"] - ob["weight"]) <= 1e-9
            and oa["bfs"] == ob["bfs"] == 2
        )
        if passed:
            local5_pass += 1
        wp = walk_profile(W, o, L=L_DEPTH)
        walk_l1_diffs.append(float(np.sum(np.abs(wp[idx[st["target"]]] - wp[idx[st["decoy"]]]))))
        res = _eval_pair(W, o, nodes, idx, elig, st["target"], st["decoy"], s, k_eval_map=base_k_cut[s])
        for op, r in res.items():
            local5_acc[op]["wins"].append(r["win"])
            local5_acc[op]["deltas_cut"].append(r["delta_rand"])
            local5_acc[op]["rank_gains"].append(r["rank_decoy"] - r["rank_target"])
            if r["score_decoy"] > 1e-12:
                local5_acc[op]["ratios"].append(r["score_target"] / r["score_decoy"])

    summary_1b = {
        "n_seeds": n_seeds,
        "local5_exact_audit_passed": local5_pass,
        "mean_walk_profile_l1_diff": float(np.mean(walk_l1_diffs)),
        "operators": {
            op: {
                "win_rate": float(np.mean(local5_acc[op]["wins"])),
                "mean_delta_at_cutoff": float(np.mean(local5_acc[op]["deltas_cut"])),
                "se_delta_at_cutoff": float(np.std(local5_acc[op]["deltas_cut"], ddof=1) / np.sqrt(n_seeds)),
                "mean_rank_gain": float(np.mean(local5_acc[op]["rank_gains"])),
                "mean_score_ratio": float(np.mean(local5_acc[op]["ratios"])) if local5_acc[op]["ratios"] else None,
            }
            for op in ALL_GRAPH_OPERATORS
        },
    }

    # --- 1C: CONTINUOUS-PERTURB (Empirical validation of Theorem 3) ---
    eps_grid = [0.0, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50]
    summary_1c = {"eps_grid": eps_grid, "rows": []}
    for eps_w in eps_grid:
        e_infs, gap_m, bnd_m_adj, bnd_m_loc, bnd_m_glob = [], [], [], [], []
        gap_p, bnd_p_adj, bnd_p_loc, bnd_p_glob = [], [], [], []
        delta_m, delta_p, win_m, win_p = [], [], [], []
        viol_m, viol_p, viol_m_adj, viol_p_adj = 0, 0, 0, 0
        for s in seeds:
            st = _build_exact_auto_stream(s)
            nodes, idx, W = build_cooccurrence_matrix(st["items"], st["probe_t"], WINDOW, GAMMA)
            o, last = build_trace_vector(st["items"], st["probe_t"], nodes, idx, H_TRACE, BETA)
            elig = eligible_mask(nodes, last, st["probe_t"], H_TRACE, H_REF)
            iba, ita = idx[st["bridge_a"]], idx[st["trace_anchor"]]
            if eps_w > 0:
                W[iba, ita] *= (1.0 + eps_w)
                W[ita, iba] = W[iba, ita]
            ia, ib = idx[st["target"]], idx[st["decoy"]]
            bnds = theorem3_bounds(W, o, ia, ib, L=L_DEPTH, lam=LAM, alpha=PPR_ALPHA,
                                   extra_swaps=[(idx[st["bridge_a"]], idx[st["bridge_b"]])])
            res = _eval_pair(W, o, nodes, idx, elig, st["target"], st["decoy"], s, k_eval_map=base_k_cut[s])
            gm, gp = res["mechanism_p"]["abs_diff"], res["ppr"]["abs_diff"]
            if gm > bnds["diff_local"] + 1e-12:
                viol_m += 1
            if gp > bnds["ppr_local"] + 1e-12:
                viol_p += 1
            if gm > bnds["diff_adjoint"] + 1e-12:
                viol_m_adj += 1
            if gp > bnds["ppr_adjoint"] + 1e-12:
                viol_p_adj += 1
            e_infs.append(bnds["E_inf"])
            gap_m.append(gm); bnd_m_adj.append(bnds["diff_adjoint"])
            bnd_m_loc.append(bnds["diff_local"]); bnd_m_glob.append(bnds["diff_global"])
            gap_p.append(gp); bnd_p_adj.append(bnds["ppr_adjoint"])
            bnd_p_loc.append(bnds["ppr_local"]); bnd_p_glob.append(bnds["ppr_global"])
            delta_m.append(res["mechanism_p"]["delta_rand"]); delta_p.append(res["ppr"]["delta_rand"])
            win_m.append(res["mechanism_p"]["win"]); win_p.append(res["ppr"]["win"])
        summary_1c["rows"].append({
            "eps_w": eps_w,
            "mean_E_inf": float(np.mean(e_infs)),
            "mech_mean_abs_diff": float(np.mean(gap_m)),
            "mech_mean_adjoint_bound": float(np.mean(bnd_m_adj)),
            "mech_mean_local_bound": float(np.mean(bnd_m_loc)),
            "mech_mean_global_bound": float(np.mean(bnd_m_glob)),
            "mech_adjoint_violations": viol_m_adj,
            "mech_bound_violations": viol_m,
            "mech_win_rate": float(np.mean(win_m)),
            "mech_delta_at_cutoff": float(np.mean(delta_m)),
            "ppr_mean_abs_diff": float(np.mean(gap_p)),
            "ppr_mean_adjoint_bound": float(np.mean(bnd_p_adj)),
            "ppr_mean_local_bound": float(np.mean(bnd_p_loc)),
            "ppr_mean_global_bound": float(np.mean(bnd_p_glob)),
            "ppr_adjoint_violations": viol_p_adj,
            "ppr_bound_violations": viol_p,
            "ppr_win_rate": float(np.mean(win_p)),
            "ppr_delta_at_cutoff": float(np.mean(delta_p)),
        })

    # --- 1D: SINGLE-CONFOUND SENSITIVITY MATRIX (6 operators x 5 confounds) ---
    confounds = ("weight_bridge_plus", "path_shorter", "freq_plus_1", "degree_hub", "fan_2hop")
    summary_1d = {}
    for cf in confounds:
        op_acc = {op: {"wins": [], "deltas_cut": [], "rank_gains": []} for op in ALL_GRAPH_OPERATORS}
        for s in seeds:
            st = _build_single_confound_stream(s, cf)
            nodes, idx, W = build_cooccurrence_matrix(st["items"], st["probe_t"], WINDOW, GAMMA)
            o, last = build_trace_vector(st["items"], st["probe_t"], nodes, idx, H_TRACE, BETA)
            elig = eligible_mask(nodes, last, st["probe_t"], H_TRACE, H_REF)
            res = _eval_pair(W, o, nodes, idx, elig, st["target"], st["decoy"], s, k_eval_map=base_k_cut[s])
            for op, r in res.items():
                op_acc[op]["wins"].append(r["win"])
                op_acc[op]["deltas_cut"].append(r["delta_rand"])
                op_acc[op]["rank_gains"].append(r["rank_decoy"] - r["rank_target"])
        summary_1d[cf] = {
            op: {
                "win_rate": float(np.mean(op_acc[op]["wins"])),
                "mean_delta_at_cutoff": float(np.mean(op_acc[op]["deltas_cut"])),
                "se_delta_at_cutoff": float(np.std(op_acc[op]["deltas_cut"], ddof=1) / np.sqrt(n_seeds)),
                "mean_rank_gain": float(np.mean(op_acc[op]["rank_gains"])),
            }
            for op in ALL_GRAPH_OPERATORS
        }

    result = {
        "experiment": "exp1_dense_bound_r9",
        "config": {
            "T": T_STREAM, "N_base": N_BASE_EVENTS, "window": WINDOW,
            "gamma": GAMMA, "beta": BETA, "h": H_TRACE, "h_ref": H_REF,
            "k": K_BUDGET, "L": L_DEPTH, "lam": LAM, "ppr_alpha": PPR_ALPHA,
        },
        "exp1a_exact_auto": summary_1a,
        "exp1b_local5_fan_asymmetry": summary_1b,
        "exp1c_continuous_perturbation": summary_1c,
        "exp1d_single_confound_matrix": summary_1d,
    }
    (out_dir / "exp1_dense_bound.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "revision_2026-11-30" / "results"
    res = run_exp1(out, n_seeds=200, seed_start=20000)
    print(f"=== EXP 1A (EXACT-AUTO, n=200, mean elig={res['exp1a_exact_auto']['mean_eligible']:.1f}) ===")
    for op, d in res["exp1a_exact_auto"]["operators"].items():
        print(f"  {op:12s}: max|diff|={d['max_abs_score_diff']:.2e}  rank={d['mean_rank']:4.1f}  "
              f"det_flip={d['cutoff_det_flip_rate']:.2f}  rand_delta={d['cutoff_rand_mean_delta']:+.3f}")
    print(f"\n=== EXP 1B (LOCAL-5-MATCH passed: {res['exp1b_local5_fan_asymmetry']['local5_exact_audit_passed']}/200) ===")
    for op, d in res["exp1b_local5_fan_asymmetry"]["operators"].items():
        print(f"  {op:12s}: win={d['win_rate']:.3f}  delta_cut={d['mean_delta_at_cutoff']:+.3f}  rk_gain={d['mean_rank_gain']:+.2f}  ratio={d['mean_score_ratio']}")
    print("\n=== EXP 1C (CONTINUOUS PERTURBATION vs THEOREM 3) ===")
    for row in res["exp1c_continuous_perturbation"]["rows"]:
        print(f"  eps={row['eps_w']:.2f} E_inf={row['mean_E_inf']:.4f} "
              f"mech_gap={row['mech_mean_abs_diff']:.5f} <= loc={row['mech_mean_local_bound']:.5f} (v={row['mech_bound_violations']}) "
              f"win={row['mech_win_rate']:.3f} d_cut={row['mech_delta_at_cutoff']:+.3f} | "
              f"ppr_gap={row['ppr_mean_abs_diff']:.5f} <= loc={row['ppr_mean_local_bound']:.5f} (v={row['ppr_bound_violations']}) d_cut={row['ppr_delta_at_cutoff']:+.3f}")
    print("\n=== EXP 1D (SINGLE-CONFOUND WIN / DELTA_CUT) ===")
    for cf, ops in res["exp1d_single_confound_matrix"].items():
        line = "  ".join(f"{op}:{ops[op]['win_rate']:.2f}({ops[op]['mean_delta_at_cutoff']:+.2f})" for op in ALL_GRAPH_OPERATORS)
        print(f"  {cf:18s} | {line}")
