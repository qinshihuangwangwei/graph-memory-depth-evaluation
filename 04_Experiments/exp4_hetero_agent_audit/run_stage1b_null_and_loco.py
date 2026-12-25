"""Stage 1B Standalone Runner: Revised Exp 4B Bipartite Null Models & Frozen-Data LOCO Sensitivity.

Strict guarantees:
  1. Strictly offline (installs offline network guard before loading any data/models).
  2. NEVER modifies or writes into frozen `exp4_hetero_agent_audit/results/` or `cache/`.
  3. Writes all outputs strictly to non-frozen `exp4_hetero_agent_audit/results_rev/`.
  4. Task 1B-1: Runs revised Module B (exact i.i.d. Rew-Wgt; 4-chain overdispersed Rew-Unw MCMC
     with n_s>=20, Geyer IPS ESS, actual score-averaging estimator MC SE, joint stopping gate)
     and audits 0.0000 invariance of ALL untouched operators vs frozen `exp4_full_results.json`.
  5. Task 1B-2: Computes LOCO [min, max] and drop-conv-26 sensitivity strictly from frozen
     `exp4_full_results.json` (zero re-running of Module A or Module C).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t

_WORKSPACE = Path(__file__).resolve().parent.parent
if str(_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE))

from exp4_hetero_agent_audit.bipartite_graph import build_bipartite_graph
from exp4_hetero_agent_audit.config import (
    CACHE_DIR,
    EXP4_ROOT,
    RESULTS_DIR,
    TOST_PRIMARY_MARGIN,
    install_offline_network_guard,
    verify_frozen_minilm_weights_strict,
    verify_offline_guard_triggers,
)
from exp4_hetero_agent_audit.data_loader import load_locomo10_verified
from exp4_hetero_agent_audit.embeddings import encode_and_cache_unique_texts
from exp4_hetero_agent_audit.entity_extractor import extract_entities_for_signals
from exp4_hetero_agent_audit.module_a_retrieval import score_conversation_queries_module_a
from exp4_hetero_agent_audit.module_b_identifiability import (
    CONFIRMATORY_C2_METHODS,
    run_module_b_identifiability,
)
from exp4_hetero_agent_audit.stats_cluster import holm_bonferroni

REV_OUT_DIR = EXP4_ROOT / "results_rev"

UNTOUCHED_METHODS = (
    "dense_contextual",
    "graph_p",
    "query_seeded_ppr",
    "recv_norm_p",
    "recv_norm_tau_utt",
    "hybrid_ppr",
    "hybrid_recv_norm_tau",
)

NULL_METHODS = (
    "graph_rewired_unweighted",
    "graph_rewired_weighted",
    "hybrid_rewired_unweighted",
    "hybrid_rewired_weighted",
)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return None if (np.isnan(obj) or np.isinf(obj)) else float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


# =============================================================================
# Task 1B-2: Lossless LOCO Sensitivity strictly from frozen exp4_full_results.json
# =============================================================================


def _summarize_cluster_subset(
    per_cluster: list[dict[str, Any]],
    *,
    null_value: float,
    tost_margin: float | None = None,
) -> dict[str, Any]:
    """Lossless cluster inference from sufficient statistics {(n_g, ybar_g)}."""
    g = len(per_cluster)
    ns = np.array([float(x["n_obs"]) for x in per_cluster], dtype=np.float64)
    ybars = np.array([float(x["mean"]) for x in per_cluster], dtype=np.float64)
    n_tot = float(np.sum(ns))
    weights = ns / n_tot

    theta_pool = float(np.sum(ns * ybars) / n_tot)
    theta_unw = float(np.mean(ybars))
    med = float(np.median(ybars))
    devs = ybars - null_value
    n_pos = int(np.sum(devs > 1e-12))
    n_neg = int(np.sum(devs < -1e-12))
    n_zero = int(g - n_pos - n_neg)

    # Exact exhaustive 2^G two-sided weighted cluster sign-flip test
    d_w = weights * devs
    t_obs = float(np.sum(d_w))
    n_perm = 1 << g
    bits = (np.arange(n_perm, dtype=np.uint32)[:, None] >> np.arange(g, dtype=np.uint32)) & 1
    signs = np.where(bits == 1, 1.0, -1.0)
    t_perm = signs @ d_w
    p_flip = float(np.mean(np.abs(t_perm) >= abs(t_obs) - 1e-12))
    p_flip_unw = float(np.mean(np.abs((signs @ devs) / g) >= abs(float(np.mean(devs))) - 1e-12))
    min_p = float(2.0 / n_perm)

    # CR1 cluster-t (df = G - 1)
    cr1_var = (g / (g - 1.0)) * float(np.sum((weights * (ybars - theta_pool)) ** 2))
    se_cr1 = float(np.sqrt(max(cr1_var, 0.0)))
    df = g - 1
    if se_cr1 > 1e-15:
        t_stat = (theta_pool - null_value) / se_cr1
        p_t = float(2.0 * student_t.sf(abs(t_stat), df=df))
        t95 = float(student_t.ppf(0.975, df=df))
        t90 = float(student_t.ppf(0.95, df=df))
        ci95_t = [theta_pool - t95 * se_cr1, theta_pool + t95 * se_cr1]
        ci90_t = [theta_pool - t90 * se_cr1, theta_pool + t90 * se_cr1]
    else:
        t_stat = 0.0 if abs(theta_pool - null_value) <= 1e-15 else float("inf")
        p_t = 1.0 if abs(theta_pool - null_value) <= 1e-15 else 0.0
        ci95_t = [theta_pool, theta_pool]
        ci90_t = [theta_pool, theta_pool]

    out: dict[str, Any] = {
        "g_eff": g,
        "n_obs": int(n_tot),
        "pooled_mean": theta_pool,
        "unweighted_conv_mean": theta_unw,
        "median_conv": med,
        "directions": {"n_pos": n_pos, "n_neg": n_neg, "n_zero": n_zero},
        "p_flip_two_sided_pooled": p_flip,
        "p_flip_two_sided_unweighted": p_flip_unw,
        "min_attainable_p_flip": min_p,
        "cr1_t": {
            "se": se_cr1,
            "t_stat": float(t_stat),
            "df": df,
            "p_two_sided": p_t,
            "ci95": ci95_t,
            "ci90": ci90_t,
        },
    }
    if tost_margin is not None:
        lo_b, hi_b = null_value - tost_margin, null_value + tost_margin
        out["tost_cr1_t_in_bounds"] = bool(ci90_t[0] > lo_b and ci90_t[1] < hi_b)
    return out


def compute_loco_from_frozen_json(frozen_data: dict[str, Any]) -> dict[str, Any]:
    """Compute lossless LOCO [min, max] & drop-conv-26 stats from frozen exp4_full_results.json."""
    c1 = frozen_data["module_a_primary"]["confirmatory_c1"]["mrr"]
    mb = frozen_data["module_b_identifiability"]["suites"]["heterogeneous_operational"]["stages"][
        "wp_optimal_mean_balanced"
    ]["methods"]
    c3 = frozen_data["module_c_hub_pool"]["confirmatory_c3_did"]["mrr"]

    # Families (matching exact Holm denominators m=2, m=5, m=2)
    families = {
        "C1_modA_mrr": {
            "null_value": 0.0,
            "tost_margin": None,
            "holm_key": "holm_adjusted_p_flip",
            "members": [
                ("Delta_C1a", "C1a_recv_norm_tau_utt_vs_ppr", c1["C1a_recv_norm_tau_utt_vs_ppr"]),
                ("Delta_C1b", "C1b_hybrid_recv_norm_tau_vs_hybrid_ppr", c1["C1b_hybrid_recv_norm_tau_vs_hybrid_ppr"]),
            ],
        },
        "C2_modB_wp_opt_bal": {
            "null_value": 0.5,
            "tost_margin": TOST_PRIMARY_MARGIN,
            "holm_key": "holm_adjusted_p_flip_c2",
            "members": [(m, m, mb[m]) for m in CONFIRMATORY_C2_METHODS],
        },
        "C3_modC_did_mrr": {
            "null_value": 0.0,
            "tost_margin": None,
            "holm_key": "holm_adjusted_p_flip",
            "members": [
                ("I_C3a", "C3a_did_recv_norm_p_vs_graph_p", c3["C3a_did_recv_norm_p_vs_graph_p"]),
                ("I_C3b", "C3b_did_recv_norm_tau_global_vs_graph_p", c3["C3b_did_recv_norm_tau_global_vs_graph_p"]),
            ],
        },
    }

    all_convs = sorted(x["cluster_id"] for x in c1["C1a_recv_norm_tau_utt_vs_ppr"]["per_cluster"])
    results: dict[str, Any] = {
        "source_file": str(RESULTS_DIR / "exp4_full_results.json"),
        "conversations": all_convs,
        "not_computable_from_frozen_data": [
            "QA-level within-cluster variance / non-cluster paired t-tests (raw per-QA arrays not stored)",
            "LOCO refitted Topo-Log logistic regression (requires refitting per-fold models on 9 conversations)",
        ],
        "families": {},
        "core_6_metrics": {},
    }

    core_map = {
        "Delta_C1a": ("C1_modA_mrr", "Delta_C1a"),
        "Delta_C1b": ("C1_modA_mrr", "Delta_C1b"),
        "WP_star_GP": ("C2_modB_wp_opt_bal", "graph_p"),
        "WP_star_Hyb": ("C2_modB_wp_opt_bal", "hybrid_ppr"),
        "I_C3a": ("C3_modC_did_mrr", "I_C3a"),
        "I_C3b": ("C3_modC_did_mrr", "I_C3b"),
    }

    for fam_name, fam_spec in families.items():
        null_v = fam_spec["null_value"]
        tm = fam_spec["tost_margin"]
        hkey = fam_spec["holm_key"]
        members = fam_spec["members"]

        # 1. Verify exact G=10 reconstruction (must be 0.00e+00 error)
        full_re = {}
        for short_name, orig_key, obj in members:
            rec = _summarize_cluster_subset(obj["per_cluster"], null_value=null_v, tost_margin=tm)
            assert abs(rec["pooled_mean"] - obj["pooled_mean"]) < 1e-12
            assert abs(rec["unweighted_conv_mean"] - obj["unweighted_conv_mean"]) < 1e-12
            assert abs(rec["median_conv"] - obj["median_conv"]) < 1e-12
            assert abs(rec["p_flip_two_sided_pooled"] - obj["sign_flip_primary"]["p_two_sided_pooled"]) < 1e-12
            full_re[short_name] = rec
        h_full = holm_bonferroni([full_re[m[0]]["p_flip_two_sided_pooled"] for m in members])
        for (short_name, _, obj), hf in zip(members, h_full):
            assert abs(hf - obj[hkey]) < 1e-12
            full_re[short_name]["p_holm"] = hf

        # 2. Leave-each-conversation-out (all 10 subsets)
        loco_by_dropped: dict[str, dict[str, Any]] = {}
        for drop_cid in all_convs:
            sub_re = {}
            for short_name, _, obj in members:
                pc_sub = [x for x in obj["per_cluster"] if x["cluster_id"] != drop_cid]
                sub_re[short_name] = _summarize_cluster_subset(pc_sub, null_value=null_v, tost_margin=tm)
            h_sub = holm_bonferroni([sub_re[m[0]]["p_flip_two_sided_pooled"] for m in members])
            for (short_name, _, _), hs in zip(members, h_sub):
                sub_re[short_name]["p_holm"] = hs
            loco_by_dropped[drop_cid] = sub_re

        # 3. Summarize LOCO [min, max] per member
        member_summaries: dict[str, Any] = {}
        for short_name, orig_key, _ in members:
            pooled_vals = [(cid, loco_by_dropped[cid][short_name]["pooled_mean"]) for cid in all_convs]
            unw_vals = [(cid, loco_by_dropped[cid][short_name]["unweighted_conv_mean"]) for cid in all_convs]
            med_vals = [(cid, loco_by_dropped[cid][short_name]["median_conv"]) for cid in all_convs]
            pflip_vals = [(cid, loco_by_dropped[cid][short_name]["p_flip_two_sided_pooled"]) for cid in all_convs]
            pholm_vals = [(cid, loco_by_dropped[cid][short_name]["p_holm"]) for cid in all_convs]

            min_p_cid, min_p_val = min(pooled_vals, key=lambda t: t[1])
            max_p_cid, max_p_val = max(pooled_vals, key=lambda t: t[1])
            min_u_cid, min_u_val = min(unw_vals, key=lambda t: t[1])
            max_u_cid, max_u_val = max(unw_vals, key=lambda t: t[1])
            min_m_cid, min_m_val = min(med_vals, key=lambda t: t[1])
            max_m_cid, max_m_val = max(med_vals, key=lambda t: t[1])

            member_summaries[short_name] = {
                "orig_key": orig_key,
                "full_G10": full_re[short_name],
                "loco_pooled_range": {
                    "min": min_p_val,
                    "min_dropped_conv": min_p_cid,
                    "max": max_p_val,
                    "max_dropped_conv": max_p_cid,
                },
                "loco_unweighted_range": {
                    "min": min_u_val,
                    "min_dropped_conv": min_u_cid,
                    "max": max_u_val,
                    "max_dropped_conv": max_u_cid,
                },
                "loco_median_range": {
                    "min": min_m_val,
                    "min_dropped_conv": min_m_cid,
                    "max": max_m_val,
                    "max_dropped_conv": max_m_cid,
                },
                "loco_p_flip_range": [min(v for _, v in pflip_vals), max(v for _, v in pflip_vals)],
                "loco_p_holm_range": [min(v for _, v in pholm_vals), max(v for _, v in pholm_vals)],
                "drop_conv_26": loco_by_dropped["conv-26"][short_name],
                "per_dropped_conv": {cid: loco_by_dropped[cid][short_name] for cid in all_convs},
            }

        results["families"][fam_name] = {
            "family_size_m": len(members),
            "null_value": null_v,
            "members": member_summaries,
        }

    for core_label, (fam_name, member_name) in core_map.items():
        results["core_6_metrics"][core_label] = results["families"][fam_name]["members"][member_name]

    return results


# =============================================================================
# Task 1B-1: Revised Module B + Untouched Operator & Table 9/S5 Diff Audit
# =============================================================================


def audit_module_b_vs_frozen(
    old_mb: dict[str, Any],
    new_mb: dict[str, Any],
) -> dict[str, Any]:
    """Audit exact 0.0000 invariance of all untouched operators & build Table 9 / S5 comparison."""
    untouched_max_abs_diff = 0.0
    untouched_nonzero: list[dict[str, Any]] = []
    null_diffs: list[dict[str, Any]] = []
    sig_reversals: list[dict[str, Any]] = []

    for suite_name in ("heterogeneous_operational", "original_inspired"):
        old_stages = old_mb["suites"][suite_name]["stages"]
        new_stages = new_mb["suites"][suite_name]["stages"]
        for stage_name in old_stages:
            os_d = old_stages[stage_name]
            ns_d = new_stages[stage_name]

            # Check stage invariants (n_pairs, max_smd, mean_delta_z_wp, topo_log)
            if os_d["n_pairs"] != ns_d["n_pairs"]:
                untouched_nonzero.append({"suite": suite_name, "stage": stage_name, "field": "n_pairs", "old": os_d["n_pairs"], "new": ns_d["n_pairs"]})
            for fld, ov, nv in (
                ("max_smd", os_d["smds"]["max_smd"], ns_d["smds"]["max_smd"]),
                ("mean_delta_z_wp", os_d["wp_skew_audit"]["mean_delta_z_wp"], ns_d["wp_skew_audit"]["mean_delta_z_wp"]),
            ):
                diff = abs(float(ov) - float(nv))
                untouched_max_abs_diff = max(untouched_max_abs_diff, diff)
                if diff > 0.0:
                    untouched_nonzero.append({"suite": suite_name, "stage": stage_name, "field": fld, "old": ov, "new": nv, "abs_diff": diff})

            if os_d["topo_log_loco"] is not None:
                diff = abs(float(os_d["topo_log_loco"]["pooled_mean"]) - float(ns_d["topo_log_loco"]["pooled_mean"]))
                untouched_max_abs_diff = max(untouched_max_abs_diff, diff)
                if diff > 0.0:
                    untouched_nonzero.append({"suite": suite_name, "stage": stage_name, "field": "topo_log_loco", "old": os_d["topo_log_loco"]["pooled_mean"], "new": ns_d["topo_log_loco"]["pooled_mean"], "abs_diff": diff})

            # Check ALL 7 untouched operators
            for m_name in UNTOUCHED_METHODS:
                om = os_d["methods"][m_name]
                nm = ns_d["methods"][m_name]
                for subk, ov, nv in (
                    ("pooled_mean", om["pooled_mean"], nm["pooled_mean"]),
                    ("unweighted_conv_mean", om["unweighted_conv_mean"], nm["unweighted_conv_mean"]),
                    ("median_conv", om["median_conv"], nm["median_conv"]),
                    ("p_flip", om["sign_flip_primary"]["p_two_sided_pooled"], nm["sign_flip_primary"]["p_two_sided_pooled"]),
                    ("ci90_t_lo", om["cr1_cluster_t"]["ci90"][0], nm["cr1_cluster_t"]["ci90"][0]),
                    ("ci90_t_hi", om["cr1_cluster_t"]["ci90"][1], nm["cr1_cluster_t"]["ci90"][1]),
                ):
                    diff = abs(float(ov) - float(nv))
                    untouched_max_abs_diff = max(untouched_max_abs_diff, diff)
                    if diff > 0.0:
                        untouched_nonzero.append({
                            "suite": suite_name,
                            "stage": stage_name,
                            "method": m_name,
                            "field": subk,
                            "old": ov,
                            "new": nv,
                            "abs_diff": diff,
                        })

            # Compare null methods
            for m_name in NULL_METHODS:
                om = os_d["methods"][m_name]
                nm = ns_d["methods"][m_name]
                old_tost = bool(om["tost"]["equivalent_dual_ci"]) if om.get("tost") else None
                new_tost = bool(nm["tost"]["equivalent_dual_ci"]) if nm.get("tost") else None
                old_p = float(om["sign_flip_primary"]["p_two_sided_pooled"])
                new_p = float(nm["sign_flip_primary"]["p_two_sided_pooled"])
                rec = {
                    "suite": suite_name,
                    "stage": stage_name,
                    "method": m_name,
                    "old_pooled": float(om["pooled_mean"]),
                    "new_pooled": float(nm["pooled_mean"]),
                    "delta_pooled": float(nm["pooled_mean"] - om["pooled_mean"]),
                    "old_p_flip": old_p,
                    "new_p_flip": new_p,
                    "old_tost_pass": old_tost,
                    "new_tost_pass": new_tost,
                    "old_ci90_boot": om["cluster_bootstrap"]["ci90"],
                    "new_ci90_boot": nm["cluster_bootstrap"]["ci90"],
                    "old_ci90_t": om["cr1_cluster_t"]["ci90"],
                    "new_ci90_t": nm["cr1_cluster_t"]["ci90"],
                }
                null_diffs.append(rec)
                if (old_p < 0.05) != (new_p < 0.05) or (old_tost != new_tost):
                    sig_reversals.append(rec)

    return {
        "untouched_max_abs_diff": untouched_max_abs_diff,
        "untouched_nonzero_diffs": untouched_nonzero,
        "null_method_comparisons": null_diffs,
        "null_significance_or_tost_changes": sig_reversals,
    }


def main() -> None:
    t0 = time.perf_counter()
    install_offline_network_guard()
    guard_status = verify_offline_guard_triggers()
    minilm_check = verify_frozen_minilm_weights_strict()
    REV_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load frozen baseline JSON (strictly read-only)
    frozen_path = RESULTS_DIR / "exp4_full_results.json"
    frozen_data = json.loads(frozen_path.read_text(encoding="utf-8"))

    # Task 1B-2: Lossless LOCO sensitivity from frozen JSON
    print("[Stage 1B] Task 1B-2: Computing lossless LOCO sensitivity from frozen exp4_full_results.json...")
    loco_res = compute_loco_from_frozen_json(frozen_data)
    loco_out_path = REV_OUT_DIR / "exp4_loco_sensitivity.json"
    loco_out_path.write_text(json.dumps(_json_safe(loco_res), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved LOCO sensitivity -> {loco_out_path}")

    # Task 1B-1: Revised Module B null models using strictly read-only frozen cached NER + MiniLM embeddings
    print("[Stage 1B] Task 1B-1: Loading frozen LoCoMo-10, cached NER, and cached MiniLM embeddings (read-only)...")
    bundle = load_locomo10_verified()
    ner_primary = json.loads((CACHE_DIR / "ner_primary.json").read_text(encoding="utf-8"))

    graphs_primary = {}
    for sig in bundle.signals:
        sid = sig.sample_id
        graphs_primary[sid] = build_bipartite_graph(
            sid, ner_primary["conversations"][sid]["utterance_mentions"], weight_mode="tf"
        )

    npz_data = np.load(CACHE_DIR / "minilm_exp4_embeddings.npz", allow_pickle=False)
    cached_texts = [str(t) for t in npz_data["texts"].tolist()]
    cached_mat = np.asarray(npz_data["embeddings"], dtype=np.float64)
    emb_lookup = {t: cached_mat[i] for i, t in enumerate(cached_texts)}
    q_ments = {
        sig.sample_id: ner_primary["conversations"][sig.sample_id]["question_mentions"]
        for sig in bundle.signals
    }

    scored_s1 = {
        sig.sample_id: score_conversation_queries_module_a(
            sig,
            graphs_primary[sig.sample_id],
            q_ments[sig.sample_id],
            emb_lookup,
            utterance_mode="primary",
            seed_strategy="S1",
        )
        for sig in bundle.signals
    }

    print("[Stage 1B] Running revised Module B (exact i.i.d. Rew-Wgt + 4-chain overdispersed Rew-Unw MCMC)...")
    t_mb0 = time.perf_counter()
    new_mb = run_module_b_identifiability(
        bundle.signals,
        bundle.labels,
        graphs_primary,
        scored_s1,
    )
    t_mb = time.perf_counter() - t_mb0
    print(f"  Revised Module B completed in {t_mb:.2f}s")

    audit_diff = audit_module_b_vs_frozen(frozen_data["module_b_identifiability"], new_mb)
    payload = {
        "stage": "Stage 1B-Addendum (Option A1: Expected Per-Draw Null Win Rate)",
        "runtime_seconds_module_b": t_mb,
        "total_runtime_seconds": time.perf_counter() - t0,
        "offline_guard_verified": guard_status,
        "minilm_weights_verified": {k: v["match"] for k, v in minilm_check.items()},
        "module_b_identifiability_revised": new_mb,
        "audit_vs_frozen_baseline": audit_diff,
    }
    mb_out_path = REV_OUT_DIR / "exp4_module_b_revised.json"
    mb_out_path.write_text(json.dumps(_json_safe(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved revised Module B -> {mb_out_path}")
    print(f"  UNTOUCHED_MAX_ABS_DIFF = {audit_diff['untouched_max_abs_diff']:.12e} (nonzero count = {len(audit_diff['untouched_nonzero_diffs'])})")
    print(f"  NULL_SIG_OR_TOST_CHANGES = {len(audit_diff['null_significance_or_tost_changes'])}")

    for nkey in ("bipartite_unweighted_rewired", "bipartite_weighted_rewired"):
        nd = new_mb["null_models_independent_diagnostics"][nkey]
        print(f"\n=== {nd['null_model_name']} ({nd['overall_status']}) ===")
        for cid, cd in sorted(nd["per_conversation"].items()):
            md = cd["mixing_diagnostic"]
            plug = cd["legacy_plugin_score_avg_diagnostic"]
            plug_wp_se = plug.get("block_bootstrap_mc_se_wp_opt_bal", plug.get("bootstrap_mc_se_wp_opt_bal"))
            print(
                f"  {cid}: R={cd['n_draws']} acc={cd['mean_acceptance_rate']:.3f} ret={cd['final_edge_retention']:.3f} "
                f"mc_se(unm/wp)={cd['mc_se_unmatched']:.5f}/{cd['mc_se_wp_opt_bal']:.5f} "
                f"plug_se(wp)={plug_wp_se:.4f} "
                f"rhat={md['split_rhat']} ess_proj={md.get('geyer_ess_proj', md.get('total_ess_post_burn'))} "
                f"approx={cd['is_approximate_null']}"
            )


if __name__ == "__main__":
    main()
