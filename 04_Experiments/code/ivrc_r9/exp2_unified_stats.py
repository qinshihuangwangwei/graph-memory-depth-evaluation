"""Experiment 2 Unified Common-Pool Statistical Suite (n=100, seeds 20000-20099).

Computes clean, bug-free common-pool benchmarks (fixed L=3, lam=0.85, alpha=0.85,
deterministic full-SVD PPMI-SVD, proper FarRec@5 Oracle, Recency, BM25, DECOY nu=0.3),
plus paired seed-block bootstrap 95% CIs, Wilcoxon signed-rank tests, and per-stream
empirical argmax distributions for both Full Pool and Real-Events-Only Pool.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ivrc.config import GenConfig
from ivrc.generator import BRIDGE_BASE, Probe, Stream, _episode_groups, _insert_bridge, _occurrences
from ivrc_r9.exp2_coupling_mechanisms import (
    BETA,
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
from ivrc_r9.exp2_smoothed_recv import score_smoothed_recv
from ivrc_r9.operators import (
    build_cooccurrence_matrix,
    build_trace_vector,
    compute_operator,
    eligible_mask,
    select_topk,
)


def _make_decoy_stream(seed: int, kappa: float = 0.50, nu: float = 0.30) -> Stream:
    """Exact replica of overwrite generator with decoy bridges (nu=0.30 at kappa=0.50)."""
    cfg = GenConfig(seed=seed, kappa=kappa, nu=nu)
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

    n_decoy = int(round(nu * len(bridges)))
    decoys = []
    if n_decoy > 0:
        edge_set = set(edges) | {(b, a) for a, b in edges}
        cands = [(a, b) for a in range(n) for b in range(n)
                 if pos[a] < pos[b] and pos[b] - pos[a] > 0.5 * T
                 and (a, b) not in edge_set and a in occ and b in occ]
        rng.shuffle(cands)
        for a, b in cands:
            if len(decoys) >= n_decoy:
                break
            ok, _mode, next_bridge, slots = _insert_bridge(items, occ, a, b, w, next_bridge, used)
            if ok:
                decoys.append((a, b))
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
    return Stream(condition=f"DECOY_k{kappa:.2f}_nu{nu:.2f}", items=items, pos=pos, occurrences=occ,
                  truth_edges=edges, bridged=bridges, decoys=decoys,
                  vocab={tok: f"tok{tok}" for tok in occ},
                  probes=probes, decoy_probes=[], meta={"seed": seed, "kappa": kappa, "nu": nu})


def _score_bm25_common_pool(items: np.ndarray, t: int, nodes: list[int],
                            o: np.ndarray, w: int = WINDOW) -> np.ndarray:
    """Common-pool BM25: each candidate's context document is all co-occurring tokens within ±w
    slots (excluding self), so dl(v) equals the full ±w context length; query is active trace S(o_t)."""
    n = len(nodes)
    q_set = {nodes[i] for i in range(n) if o[i] > 0}
    if not q_set:
        return np.zeros(n, dtype=float)
    seq = items[:t]
    idx = {tok: i for i, tok in enumerate(nodes)}
    docs: list[dict[int, int]] = [{} for _ in range(n)]
    doc_lens = np.zeros(n, dtype=float)
    T_p = len(seq)
    for pos, tok in enumerate(seq):
        i = idx[int(tok)]
        lo = max(0, pos - w)
        hi = min(T_p, pos + w + 1)
        doc_lens[i] += (hi - lo - 1)
        d = docs[i]
        for j in range(lo, hi):
            if j == pos:
                continue
            qt = int(seq[j])
            if qt in q_set:
                d[qt] = d.get(qt, 0) + 1
    doc_lens = np.maximum(1.0, doc_lens)
    avgdl = float(np.mean(doc_lens))
    df = {qt: sum(1 for d in docs if qt in d) for qt in q_set}
    k1, b_bm = 1.5, 0.75
    scores = np.zeros(n, dtype=float)
    for i, d in enumerate(docs):
        if not d:
            continue
        dl = doc_lens[i]
        sc = 0.0
        for qt, tf in d.items():
            idf = math.log((n - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            sc += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b_bm + b_bm * dl / avgdl))
        scores[i] = sc
    return scores


def run_unified_stats(out_dir: Path, n_seeds: int = 100, seed_start: int = 20000) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(seed_start, seed_start + n_seeds))
    key_kappas = (0.0, 0.25, 0.40, 0.50, 0.65, 0.75, 1.0)

    # Track per-seed scores across key_kappas + DECOY (kappa=0.50, nu=0.30)
    ops_full = ("mech_full", "ppr_full", "sym_full", "recv_full", "recv_tau_full",
                "onestep_full", "onehop_raw_full", "ppmi_full",
                "freq_full", "recency_full", "bm25_full", "random_full", "oracle_full")
    ops_real = ("mech_real", "ppr_real", "sym_real", "recv_real", "recv_tau_real", "onestep_real")
    all_keys = ops_full + ops_real

    per_cond: dict[str, dict[str, list[float]]] = {}
    cond_specs = [(f"{kv:.2f}", kv, 0.0) for kv in key_kappas] + [("DECOY", 0.50, 0.30)]

    for cname, kv, nu in cond_specs:
        acc = {k: [] for k in all_keys}
        for s in seeds:
            st = _make_decoy_stream(s, kappa=kv, nu=nu) if nu > 0 else _make_overwrite_stream_kappa(s, kv)
            rng = np.random.default_rng(s * 97 + 13)
            ft_cut = FAR_FRAC * st.T
            pm = {k: [] for k in all_keys}
            for pr in st.probes:
                ft = {a for a, d in pr.distances.items() if d > ft_cut}
                if not ft:
                    continue
                t = pr.t
                nodes, idx, W = build_cooccurrence_matrix(st.items, t, WINDOW, GAMMA)
                o, last = build_trace_vector(st.items, t, nodes, idx, H_TRACE, BETA)
                ef = eligible_mask(nodes, last, t, H_TRACE, H_REF)
                er = ef & np.array([tok < 1000 for tok in nodes], dtype=bool)
                far_elig = [a for a in ft if a in idx and ef[idx[a]]]

                sm = compute_operator("mechanism_p", W, o, L=L_DEPTH, lam=LAM)
                sp = compute_operator("ppr", W, o, alpha=PPR_ALPHA)
                ss = compute_operator("sym_diff", W, o, L=L_DEPTH, lam=LAM)
                sr = compute_operator("recv_norm_p", W, o, L=L_DEPTH, lam=LAM)
                stau = score_smoothed_recv(W, o, L=L_DEPTH, lam=LAM)
                s1p = compute_operator("one_step_p", W, o, lam=LAM)
                s1r = compute_operator("one_hop_raw", W, o)
                sppmi = compute_operator("ppmi_svd", W, o, svd_dim=30)

                counts = np.bincount(st.items[:t], minlength=max(nodes) + 1)
                sfreq = np.array([float(counts[tok]) for tok in nodes], dtype=float)
                srec = np.array([1.0 / max(1, t - last[tok]) for tok in nodes], dtype=float)
                sbm25 = _score_bm25_common_pool(st.items, t, nodes, o, w=WINDOW)

                scored_pairs = [
                    ("mech_full", sm, ef), ("ppr_full", sp, ef), ("sym_full", ss, ef),
                    ("recv_full", sr, ef), ("recv_tau_full", stau, ef),
                    ("onestep_full", s1p, ef), ("onehop_raw_full", s1r, ef), ("ppmi_full", sppmi, ef),
                    ("freq_full", sfreq, ef), ("recency_full", srec, ef), ("bm25_full", sbm25, ef),
                    ("mech_real", sm, er), ("ppr_real", sp, er), ("sym_real", ss, er),
                    ("recv_real", sr, er), ("recv_tau_real", stau, er), ("onestep_real", s1p, er),
                ]
                for key, sc, el in scored_pairs:
                    top = set(select_topk(sc, nodes, el, K_BUDGET, tie_mode="randomized", rng=rng))
                    pm[key].append(len(top & ft) / len(ft))

                elig_nodes = [nodes[i] for i in range(len(nodes)) if ef[i]]
                if elig_nodes:
                    pick = rng.choice(elig_nodes, size=min(K_BUDGET, len(elig_nodes)), replace=False)
                    pm["random_full"].append(len(set(int(x) for x in pick) & ft) / len(ft))
                else:
                    pm["random_full"].append(0.0)
                pm["oracle_full"].append(min(K_BUDGET, len(far_elig)) / len(ft))

            for k in all_keys:
                if pm[k]:
                    acc[k].append(float(np.mean(pm[k])))
        per_cond[cname] = acc

    # Summary means + SEs
    summary = {}
    for cname, acc in per_cond.items():
        summary[cname] = {
            k: {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(len(v)))}
            for k, v in acc.items()
        }

    # Paired bootstrap (10,000 draws) + Wilcoxon tests
    rng_b = np.random.default_rng(20261201)
    boot_idx = rng_b.integers(0, n_seeds, size=(10000, n_seeds))

    def paired_test(a_list: list[float], b_list: list[float]) -> dict:
        diff = np.array(a_list) - np.array(b_list)
        bm = diff[boot_idx].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        _, pval = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        return {"mean_diff": float(diff.mean()), "ci95": [float(lo), float(hi)], "wilcoxon_p": float(pval)}

    contrasts = {
        "full_mech_040_vs_025": paired_test(per_cond["0.40"]["mech_full"], per_cond["0.25"]["mech_full"]),
        "full_mech_050_vs_025": paired_test(per_cond["0.50"]["mech_full"], per_cond["0.25"]["mech_full"]),
        "full_mech_040_vs_075": paired_test(per_cond["0.40"]["mech_full"], per_cond["0.75"]["mech_full"]),
        "full_mech_040_vs_100": paired_test(per_cond["0.40"]["mech_full"], per_cond["1.00"]["mech_full"]),
        "full_mech_050_vs_100": paired_test(per_cond["0.50"]["mech_full"], per_cond["1.00"]["mech_full"]),
        "full_mech_vs_ppr_050": paired_test(per_cond["0.50"]["mech_full"], per_cond["0.50"]["ppr_full"]),
        "full_mech_vs_ppr_100": paired_test(per_cond["1.00"]["mech_full"], per_cond["1.00"]["ppr_full"]),
        "real_recv_vs_ppr_100": paired_test(per_cond["1.00"]["recv_real"], per_cond["1.00"]["ppr_real"]),
        "real_recv_vs_mech_100": paired_test(per_cond["1.00"]["recv_real"], per_cond["1.00"]["mech_real"]),
        "real_sym_vs_ppr_100": paired_test(per_cond["1.00"]["sym_real"], per_cond["1.00"]["ppr_real"]),
        "real_recv_tau_vs_ppr_100": paired_test(per_cond["1.00"]["recv_tau_real"], per_cond["1.00"]["ppr_real"]),
        "real_mech_vs_full_mech_100": paired_test(per_cond["1.00"]["mech_real"], per_cond["1.00"]["mech_full"]),
        "decoy_recv_real_vs_ppr_real": paired_test(per_cond["DECOY"]["recv_real"], per_cond["DECOY"]["ppr_real"]),
    }

    # Per-stream empirical argmax over kappa in {0.25, 0.40, 0.50, 0.65, 0.75, 1.00}
    pos_ks = ("0.25", "0.40", "0.50", "0.65", "0.75", "1.00")
    argmax_full = {k: 0 for k in pos_ks}
    argmax_recv_real = {k: 0 for k in pos_ks}
    for i in range(n_seeds):
        vals_f = [per_cond[k]["mech_full"][i] for k in pos_ks]
        argmax_full[pos_ks[int(np.argmax(vals_f))]] += 1
        vals_r = [per_cond[k]["recv_real"][i] for k in pos_ks]
        argmax_recv_real[pos_ks[int(np.argmax(vals_r))]] += 1

    out = {
        "experiment": "exp2_unified_common_pool_stats_r10",
        "n_seeds": n_seeds,
        "seed_range": [seed_start, seed_start + n_seeds - 1],
        "summary": summary,
        "contrasts": contrasts,
        "per_stream_argmax_mech_full": argmax_full,
        "per_stream_argmax_recv_real": argmax_recv_real,
    }
    (out_dir / "exp2_unified_stats.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parents[2] / "revision_2026-11-30" / "results"
    res = run_unified_stats(out_dir, n_seeds=100, seed_start=20000)
    print("=== UNIFIED COMMON-POOL SUMMARY (n=100) ===")
    for cname in ("0.00", "0.25", "0.50", "0.75", "1.00", "DECOY"):
        s = res["summary"][cname]
        print(f"  {cname:6s} | mech={s['mech_full']['mean']:.3f} ppr={s['ppr_full']['mean']:.3f} "
              f"1stP={s['onestep_full']['mean']:.3f} 1hRaw={s['onehop_raw_full']['mean']:.3f} "
              f"ppmi={s['ppmi_full']['mean']:.3f} freq={s['freq_full']['mean']:.3f} "
              f"rec={s['recency_full']['mean']:.3f} bm25={s['bm25_full']['mean']:.3f} "
              f"rand={s['random_full']['mean']:.3f} orac={s['oracle_full']['mean']:.3f}")
    print("\n=== PAIRED CONTRASTS ===")
    for k, v in res["contrasts"].items():
        print(f"  {k:28s}: {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] p={v['wilcoxon_p']:.2e}")
    print("\n=== PER-STREAM ARGMAX ===")
    print("  Mech-P (Full):", res["per_stream_argmax_mech_full"])
    print("  RecvNorm (Real):", res["per_stream_argmax_recv_real"])
