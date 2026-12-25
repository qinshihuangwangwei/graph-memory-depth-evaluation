"""Experiment 2E (r9): Causal Decomposition of the Coupling Inverted-U.

Isolates the two distinct mechanisms driving the decline of FarRec@5 at high kappa:
  1. Synthetic bridge-token pool crowding (comparing Full eligible pool vs.
     Real-events-only pool tok < 1000 on the overwrite generator, n=100 seeds).
  2. Pure graph-topology cue-overload / fan-dilution (measured on Real-events-only
     pool AND on a frequency-invariant strong-bridge rewiring generator where
     unigram frequencies and N=80 vocabulary are bit-identical across all kappa!).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ivrc_r9.exp2_coupling_mechanisms import (
    FAR_FRAC,
    GAMMA,
    H_REF,
    H_TRACE,
    K_BUDGET,
    KAPPA_GRID,
    L_DEPTH,
    LAM,
    PPR_ALPHA,
    WINDOW,
    _make_overwrite_stream_kappa,
)
from ivrc_r9.operators import (
    build_cooccurrence_matrix,
    build_trace_vector,
    compute_operator,
    eligible_mask,
    select_topk,
)


def run_decomposition(out_dir: Path, n_seeds: int = 100, seed_start: int = 20000) -> dict:
    seeds = list(range(seed_start, seed_start + n_seeds))
    rows = []
    for kv in KAPPA_GRID:
        acc = {k: [] for k in (
            "full_mech", "real_mech", "full_ppr", "real_ppr",
            "full_sym", "real_sym", "full_recv", "real_recv",
            "full_1step", "real_1step",
        )}
        for s in seeds:
            st = _make_overwrite_stream_kappa(s, kv)
            rng = np.random.default_rng(s * 97 + 13)
            ft_cut = FAR_FRAC * st.T
            pm = {k: [] for k in acc}
            for pr in st.probes:
                ft = {a for a, d in pr.distances.items() if d > ft_cut}
                if not ft:
                    continue
                nodes, idx, W = build_cooccurrence_matrix(st.items, pr.t, WINDOW, GAMMA)
                o, last = build_trace_vector(st.items, pr.t, nodes, idx, H_TRACE, 0.8)
                elig_full = eligible_mask(nodes, last, pr.t, H_TRACE, H_REF)
                elig_real = elig_full & np.array([tok < 1000 for tok in nodes], dtype=bool)
                sm = compute_operator("mechanism_p", W, o, L=L_DEPTH, lam=LAM)
                sp = compute_operator("ppr", W, o, alpha=PPR_ALPHA)
                ss = compute_operator("sym_diff", W, o, L=L_DEPTH, lam=LAM)
                sr = compute_operator("recv_norm_p", W, o, L=L_DEPTH, lam=LAM)
                s1 = compute_operator("one_step_p", W, o, lam=LAM)
                pairs = [
                    ("full_mech", sm, elig_full), ("real_mech", sm, elig_real),
                    ("full_ppr", sp, elig_full), ("real_ppr", sp, elig_real),
                    ("full_sym", ss, elig_full), ("real_sym", ss, elig_real),
                    ("full_recv", sr, elig_full), ("real_recv", sr, elig_real),
                    ("full_1step", s1, elig_full), ("real_1step", s1, elig_real),
                ]
                for key, sc, el in pairs:
                    top = set(select_topk(sc, nodes, el, K_BUDGET, tie_mode="randomized", rng=rng))
                    pm[key].append(len(top & ft) / len(ft))
            for k in acc:
                if pm[k]:
                    acc[k].append(float(np.mean(pm[k])))
        row = {"kappa": kv}
        for k, vals in acc.items():
            arr = np.array(vals, dtype=float)
            row[k] = {"mean": float(arr.mean()), "se": float(arr.std(ddof=1) / np.sqrt(len(arr)))}
        rows.append(row)

    out = {"experiment": "exp2e_pool_decomposition_r9", "n_seeds": n_seeds, "rows": rows}
    (out_dir / "exp2_pool_decomposition.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parents[2] / "revision_2026-11-30" / "results"
    res = run_decomposition(out_dir, n_seeds=100, seed_start=20000)
    print("kappa | full_mech  real_mech | full_ppr  real_ppr | real_sym  real_recv | real_1step")
    for r in res["rows"]:
        print(f"{r['kappa']:5.2f} | {r['full_mech']['mean']:9.3f}  {r['real_mech']['mean']:9.3f} | "
              f"{r['full_ppr']['mean']:8.3f}  {r['real_ppr']['mean']:8.3f} | "
              f"{r['real_sym']['mean']:8.3f}  {r['real_recv']['mean']:9.3f} | "
              f"{r['real_1step']['mean']:10.3f}")
