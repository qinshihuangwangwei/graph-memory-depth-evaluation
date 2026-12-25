"""Full 10-condition extension of ivrc_r9.exp2_unified_stats, retaining per-seed scores."""
from synthetic import base
from ivrc_r9.exp2_unified_stats import (
    KAPPA_GRID, _make_overwrite_stream_kappa, _make_decoy_stream, _score_bm25_common_pool,
    FAR_FRAC, WINDOW, GAMMA, H_TRACE, BETA, H_REF, K_BUDGET, L_DEPTH, LAM, PPR_ALPHA,
    build_cooccurrence_matrix,build_trace_vector,eligible_mask,compute_operator,score_smoothed_recv,select_topk)
import json
import numpy as np
def run_complete_grid( n_seeds: int = 100, seed_start: int = 20000) -> dict:
    seeds = list(range(seed_start, seed_start + n_seeds))
    key_kappas = KAPPA_GRID

    # Track per-seed scores across key_kappas + DECOY (kappa=0.50, nu=0.30)
    ops_full = ("mech_full", "ppr_full", "sym_full", "recv_full", "recv_tau_full",
                "onestep_full", "onehop_raw_full", "ppmi_full",
                "freq_full", "recency_full", "bm25_full", "random_full", "oracle_full")
    ops_real = ("mech_real", "ppr_real", "sym_real", "recv_real", "recv_tau_real", "onestep_real")
    all_keys = ops_full + ops_real + ("bridge_share","size")

    per_cond: dict[str, dict[str, list[float]]] = {}
    cond_specs = [(f"{kv:.2f}", kv, 0.0) for kv in key_kappas] + [("DECOY", 0.50, 0.30)]

    for cname, kv, nu in cond_specs:
        print(cname,flush=True)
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
                    if key=="mech_full":
                        pm["bridge_share"].append(sum(v>=1000 for v in top)/max(len(top),1))
                        pm["size"].append(len(nodes))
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


    boot=np.random.default_rng(20261201).integers(0,n_seeds,size=(10000,n_seeds))
    for k,d in per_cond.items():
        for key in ("recv","recv_tau","sym"):
            x=np.array(d[key+"_real"])-d["mech_real"]-(np.array(d[key+"_full"])-d["mech_full"])
            summary[k]["interaction_"+key]=dict(mean=float(x.mean()),ci=np.percentile(x[boot].mean(1),[2.5,97.5]).tolist())
    out=dict(summary=summary,by_seed=per_cond)
    (base/"coupling_grid.json").write_text(json.dumps(out,indent=1))
    return out
if __name__=="__main__":run_complete_grid()

