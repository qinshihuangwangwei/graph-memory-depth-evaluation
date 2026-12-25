"""Test degree-smoothed receiver normalization (D + tau*I)^{-1} a_t on Full & Real pools (n=100)."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ivrc_r9.exp2_coupling_mechanisms import (
    FAR_FRAC, GAMMA, H_REF, H_TRACE, K_BUDGET, KAPPA_GRID, L_DEPTH, LAM, WINDOW,
    _make_overwrite_stream_kappa,
)
from ivrc_r9.operators import (
    build_cooccurrence_matrix, build_trace_vector, eligible_mask,
    score_mechanism_p, score_recv_norm_tau, select_topk,
)

TAU_MULTIPLIERS: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, float("inf"))


def score_smoothed_recv(W: np.ndarray, o: np.ndarray, *, L: int = 3,
                        lam: float = 0.85, tau_mult: float = 1.0) -> np.ndarray:
    return score_recv_norm_tau(W, o, L=L, lam=lam, tau_mult=tau_mult)


def run_tau_sensitivity(out_dir: Path, n_seeds: int = 50, seed_start: int = 20000,
                        kappas: tuple[float, ...] = (0.50, 1.00),
                        tau_mults: tuple[float, ...] = TAU_MULTIPLIERS) -> dict:
    """Sensitivity sweep over divisive semi-saturation multiplier c = tau / median(d_v > 0)."""
    seeds = list(range(seed_start, seed_start + n_seeds))
    results_by_kappa: dict[str, list[dict]] = {}
    for kv in kappas:
        # Cache probe-level (nodes, ef, er, ft, a_t, d_vec, med_d) once per seed
        cached: list[list[tuple[list[int], np.ndarray, np.ndarray, set[int], np.ndarray, np.ndarray, float]]] = []
        for s in seeds:
            st = _make_overwrite_stream_kappa(s, kv)
            ft_cut = FAR_FRAC * st.T
            plist = []
            for pr in st.probes:
                ft = {a for a, d in pr.distances.items() if d > ft_cut}
                if not ft:
                    continue
                nodes, idx, W = build_cooccurrence_matrix(st.items, pr.t, WINDOW, GAMMA)
                o, last = build_trace_vector(st.items, pr.t, nodes, idx, H_TRACE, 0.8)
                ef = eligible_mask(nodes, last, pr.t, H_TRACE, H_REF)
                er = ef & np.array([tok < 1000 for tok in nodes], dtype=bool)
                a = score_mechanism_p(W, o, L=L_DEPTH, lam=LAM)
                d = W.sum(axis=1)
                pos = d[d > 0]
                med = float(np.median(pos)) if len(pos) > 0 else 1.0
                plist.append((nodes, ef, er, ft, a, d, med))
            cached.append(plist)

        rows = []
        for c in tau_mults:
            full_vals, real_vals = [], []
            for s, plist in zip(seeds, cached):
                rng = np.random.default_rng(s * 97 + 13)
                pf, pr_l = [], []
                for nodes, ef, er, ft, a, d, med in plist:
                    if np.isinf(c):
                        sc = a
                    elif c == 0.0:
                        sc = np.divide(a, d, out=np.zeros_like(a), where=d > 0)
                    else:
                        denom = d + c * med
                        sc = np.divide(a, denom, out=np.zeros_like(a), where=denom > 0)
                    top_f = set(select_topk(sc, nodes, ef, K_BUDGET, tie_mode="randomized", rng=rng))
                    top_r = set(select_topk(sc, nodes, er, K_BUDGET, tie_mode="randomized", rng=rng))
                    pf.append(len(top_f & ft) / len(ft))
                    pr_l.append(len(top_r & ft) / len(ft))
                if pf:
                    full_vals.append(float(np.mean(pf)))
                    real_vals.append(float(np.mean(pr_l)))
            rows.append({
                "tau_mult": "inf" if np.isinf(c) else float(c),
                "full_pool": {
                    "mean": float(np.mean(full_vals)),
                    "se": float(np.std(full_vals, ddof=1) / np.sqrt(len(full_vals))),
                },
                "real_pool": {
                    "mean": float(np.mean(real_vals)),
                    "se": float(np.std(real_vals, ddof=1) / np.sqrt(len(real_vals))),
                },
            })
        results_by_kappa[f"{kv:.2f}"] = rows

    out = {
        "experiment": "exp2e_tau_sensitivity_r10",
        "n_seeds": n_seeds,
        "seed_range": [seed_start, seed_start + n_seeds - 1],
        "tau_rule": "c * median(d_v > 0)",
        "kappas": results_by_kappa,
    }
    (out_dir / "exp2_tau_sensitivity.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_smoothed(out_dir: Path, n_seeds: int = 100, seed_start: int = 20000) -> dict:
    seeds = list(range(seed_start, seed_start + n_seeds))
    rows = []
    for kv in KAPPA_GRID:
        full_sm, real_sm = [], []
        for s in seeds:
            st = _make_overwrite_stream_kappa(s, kv)
            rng = np.random.default_rng(s * 97 + 13)
            ft_cut = FAR_FRAC * st.T
            pf, pr_l = [], []
            for pr in st.probes:
                ft = {a for a, d in pr.distances.items() if d > ft_cut}
                if not ft:
                    continue
                nodes, idx, W = build_cooccurrence_matrix(st.items, pr.t, WINDOW, GAMMA)
                o, last = build_trace_vector(st.items, pr.t, nodes, idx, H_TRACE, 0.8)
                ef = eligible_mask(nodes, last, pr.t, H_TRACE, H_REF)
                er = ef & np.array([tok < 1000 for tok in nodes], dtype=bool)
                sc = score_smoothed_recv(W, o, L=L_DEPTH, lam=LAM)
                top_f = set(select_topk(sc, nodes, ef, K_BUDGET, tie_mode="randomized", rng=rng))
                top_r = set(select_topk(sc, nodes, er, K_BUDGET, tie_mode="randomized", rng=rng))
                pf.append(len(top_f & ft) / len(ft))
                pr_l.append(len(top_r & ft) / len(ft))
            if pf:
                full_sm.append(float(np.mean(pf)))
                real_sm.append(float(np.mean(pr_l)))
        rows.append({
            "kappa": kv,
            "full_recv_smooth": {"mean": float(np.mean(full_sm)), "se": float(np.std(full_sm, ddof=1) / np.sqrt(len(full_sm)))},
            "real_recv_smooth": {"mean": float(np.mean(real_sm)), "se": float(np.std(real_sm, ddof=1) / np.sqrt(len(real_sm)))},
        })
    out = {"experiment": "exp2e_smoothed_recv_r9_1", "n_seeds": n_seeds, "tau_rule": "median_positive_weighted_degree", "rows": rows}
    (out_dir / "exp2_smoothed_recv.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau-only", action="store_true", help="Run only n=50 tau sensitivity sweep")
    args = ap.parse_args()
    out = Path(__file__).resolve().parents[2] / "revision_2026-11-30" / "results"
    if not args.tau_only:
        res = run_smoothed(out, n_seeds=100, seed_start=20000)
        for r in res["rows"]:
            print(f"k={r['kappa']:.2f}: full_smooth={r['full_recv_smooth']['mean']:.3f}  real_smooth={r['real_recv_smooth']['mean']:.3f}")
    tau_res = run_tau_sensitivity(out, n_seeds=50, seed_start=20000)
    for kv, rows in tau_res["kappas"].items():
        print(f"=== tau sweep kappa={kv} (n=50) ===")
        for r in rows:
            fp, rp = r["full_pool"], r["real_pool"]
            print(f"  c={str(r['tau_mult']):>4s}  Full={fp['mean']:.4f} +/- {fp['se']:.4f}  Real={rp['mean']:.4f} +/- {rp['se']:.4f}")
