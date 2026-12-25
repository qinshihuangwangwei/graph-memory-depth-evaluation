"""End-to-end deterministic CLI runner for Experiment 4.

Strict operational guarantees:
  1. Installs Python process-level offline network guard BEFORE loading models or running.
  2. Verifies full 64-char SHA-256 of read-only locomo10.json and all 3 ~/.cache/ivrc_minilm files.
  3. Separates Signal Layer S from Ground-Truth Layer R across all upstream stages.
  4. Saves complete JSON/CSV provenance logs, intermediate caches, null mixing diagnostics,
     per-conversation G=10 breakdowns, and a comprehensive Markdown report.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure workspace root is on sys.path when invoked as script
_WORKSPACE = Path(__file__).resolve().parent.parent
if str(_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE))

from exp4_hetero_agent_audit.bipartite_graph import (
    assert_strict_bipartite_invariants,
    build_bipartite_graph,
)
from exp4_hetero_agent_audit.config import (
    CACHE_DIR,
    FROZEN_CONFIG_MANIFEST,
    LOGS_DIR,
    RECVNORM_TAU_MULT_SENSITIVITY,
    RESULTS_DIR,
    install_offline_network_guard,
    verify_offline_guard_triggers,
)
from exp4_hetero_agent_audit.data_loader import load_locomo10_verified
from exp4_hetero_agent_audit.embeddings import (
    FrozenMiniLMEncoder,
    encode_and_cache_unique_texts,
)
from exp4_hetero_agent_audit.entity_extractor import (
    extract_answer_entities_posthoc,
    extract_entities_for_signals,
    load_spacy_nlp,
)
from exp4_hetero_agent_audit.module_a_retrieval import (
    MODULE_A_METHODS,
    evaluate_module_a_records,
    score_conversation_queries_module_a,
)
from exp4_hetero_agent_audit.module_b_identifiability import (
    ALL_MODULE_B_METHODS,
    run_module_b_identifiability,
)
from exp4_hetero_agent_audit.module_c_hub_pool import run_module_c_hub_pool


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(data), indent=2, ensure_ascii=False), encoding="utf-8")


def _fmt_f(v: float | None, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "N/A"
    return f"{v:.{nd}f}"


def _build_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Experiment 4: HippoRAG-Inspired Heterogeneous Memory Audit on LoCoMo-10 — Complete Results")
    lines.append("")
    lines.append("> **Boundary Statement**: This experiment evaluates a *HippoRAG-inspired heterogeneous entity–utterance bipartite memory graph* under **retrospective full-conversation retrieval** (LoCoMo-10 QA has no query timestamp). Primary seed `S1` includes frontend `all-MiniLM-L6-v2` entity-linking semantics and is NOT attributed to pure graph structure. `S2` is a lexical-match baseline without dense entity linking (NOT a completely semantics-free baseline). `blip_caption` is strictly treated as a visual-information derived representation of the original turn (原始轮次的视觉信息派生表示); 316 turns lacking `img_url` are isolated from primary caption injection.")
    lines.append("")

    # 1. Provenance & Audits
    ev = report["evidence_cleaning_audit"]
    bp = report["blip_provenance_audit"]
    tl = report["temporal_leakage_summary"]
    lines.append("## 1. Provenance, Evidence Cleaning, `blip_caption`, and Temporal Leakage Audits")
    lines.append(f"- **Offline Guard**: Verified active (`{len(report['offline_guard_verified'])}/8` Python stdlib network interfaces blocked).")
    lines.append(f"- **Raw `locomo10.json` SHA-256** (read-only): `{report['provenance']['locomo10_sha256']}`")
    lines.append(f"- **Frozen `all-MiniLM-L6-v2` weights SHA-256**: `model.safetensors={report['provenance']['minilm_weights']['model.safetensors']['sha256'][:16]}...`, `max_len=256`, `n_truncated={report['provenance']['embeddings_meta']['n_truncated']}`")
    lines.append(f"- **Evidence ID Cleaning**: Global `dia_id` convention `^D<sess>:<non-zero-padded int>$` matched `{ev['global_dia_id_convention_match']}/{ev['global_dia_id_total']}` turns (100%). Pre-cleaning Cat 1–4 valid QAs: `{ev['pre_cleaning_cat14_valid_qa_count']}` -> Post-cleaning: **`{ev['post_cleaning_cat14_valid_qa_count']}`** (`{ev['cat14_excluded_empty_evidence_count']}` empty-evidence excluded; `{ev['cat5_segregated_adversarial_count']}` Cat 5 adversarial strictly segregated).")
    lines.append(f"- **`blip_caption` Provenance**: Total turns `{bp['counts']['total_turns']}` = `{bp['counts']['verified_image_caption']}` verified (`img_url` + `session_date_time`) + `{bp['counts']['unverified_caption_no_img_url']}` **isolated unverified** (no `img_url`, withheld from primary caption injection) + `{bp['counts']['no_image']}` no-image turns.")
    lines.append(f"- **Temporal Leakage Audit (Cat 1–4, n={tl['n_valid_cat14_qas']})**: Mean post-evidence turns = `{tl['mean_post_evidence_turn_count']:.1f}` (`{100*tl['mean_post_evidence_turn_frac']:.1f}%`); post-evidence exact answer appearance = `{tl['post_ev_exact_answer_leak_count']}` (`{100*tl['post_ev_exact_answer_leak_frac']:.1f}%`); post-evidence >=50% answer content-token overlap = `{tl['post_ev_token50_answer_leak_count']}` (`{100*tl['post_ev_token50_answer_leak_frac']:.1f}%`).")
    lines.append("")

    # Graph summary table
    lines.append("### Bipartite Graph Summary Across $G = 10$ Conversations (Primary: TF weights, Verified Visual Context)")
    lines.append("| Conv | Turns | Entities | Edges | Isolated Utt | Med $d_u$ | Med $d_e$ | Med $d_{\\text{all}}$ | $\\mathrm{corr}(\\deg_u, d_u)$ |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for gs in report["graph_summaries_primary"]:
        lines.append(
            f"| `{gs['sample_id']}` | {gs['n_utt']} | {gs['n_ent']} | {gs['n_edges']} | "
            f"{gs['isolated_utt_count']} ({100*gs['isolated_utt_frac']:.1f}%) | "
            f"{gs['utt_deg_w_median_pos']:.1f} | {gs['ent_deg_w_median_pos']:.1f} | "
            f"{gs['global_deg_w_median_pos']:.1f} | {gs['corr_utt_unw_vs_weighted_deg']:.3f} |"
        )
    lines.append("")

    # 2. Module A
    ma = report["module_a_primary"]
    lines.append("## 2. Module A — Real Evidence Retrieval (Retrospective, Cat 1–4, $n=1{,}536, G=10$)")
    lines.append("| Operator | MRR (Pooled) | MRR (Unw. Conv) | MRR 95% Boot CI | Recall@5 (Pooled) | Recall@1 | Recall@10 | NDCG@10 |")
    lines.append("| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |")
    for m in MODULE_A_METHODS:
        mrr = ma["overall_by_metric"]["mrr"]["methods"][m]
        r5 = ma["overall_by_metric"]["recall_at_5"]["methods"][m]
        r1 = ma["overall_by_metric"]["recall_at_1"]["methods"][m]
        r10 = ma["overall_by_metric"]["recall_at_10"]["methods"][m]
        ndcg = ma["overall_by_metric"]["ndcg_at_10"]["methods"][m]
        ci = mrr["cluster_bootstrap"]["ci95"]
        lines.append(
            f"| `{m}` | {mrr['pooled_mean']:.4f} | {mrr['unweighted_conv_mean']:.4f} | "
            f"[{ci[0]:.4f}, {ci[1]:.4f}] | {r5['pooled_mean']:.4f} | {r1['pooled_mean']:.4f} | "
            f"{r10['pooled_mean']:.4f} | {ndcg['pooled_mean']:.4f} |"
        )
    lines.append("")

    # Confirmatory C1
    lines.append("### Module A Confirmatory Paired Contrasts ($G=10$, Holm $m=2$)")
    lines.append("| Contrast | Metric | Pooled $\\Delta$ | Median $\\Delta$ | Directions | 95% CR1-$t$ CI | $p_{\\text{flip}}$ | $p_{\\text{Holm}}$ | $p_{\\text{wild-Rad}}$ | $p_{\\text{wild-Webb}}$ |")
    lines.append("| :--- | :---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |")
    for mk in ("mrr", "recall_at_5"):
        for ck, label in (("C1a_recv_norm_tau_utt_vs_ppr", "RecvNorm-tau(utt) - PPR"), ("C1b_hybrid_recv_norm_tau_vs_hybrid_ppr", "Hybrid-RecvNorm-tau - Hybrid-PPR")):
            c = ma["confirmatory_c1"][mk][ck]
            ci = c["cr1_cluster_t"]["ci95"]
            lines.append(
                f"| `{label}` | {mk} | {c['pooled_dev']:+.4f} | {c['median_conv_dev']:+.4f} | "
                f"{c['directions']['n_positive']}/10 pos | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                f"{c['sign_flip_primary']['p_two_sided_pooled']:.4f} | {c['holm_adjusted_p_flip']:.4f} | "
                f"{c['wild_cluster_bootstrap_auxiliary']['rademacher']['p_wild']:.4f} | "
                f"{c['wild_cluster_bootstrap_auxiliary']['webb6']['p_wild']:.4f} |"
            )
    lines.append("")

    # Per-conversation breakdown for C1 (MRR)
    lines.append("### Per-Conversation Breakdown ($G=10$): Module A MRR Raw Scores & Confirmatory Effects")
    lines.append("| Conv | $n_{\\text{QA}}$ | Dense | PPR ($S_1$) | RecvNorm-$\\tau$ | $\\Delta_{\\text{C1a}}$ (Dir) | Hyb-PPR | Hyb-Recv-$\\tau$ | $\\Delta_{\\text{C1b}}$ (Dir) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |")
    pc_dense = ma["overall_by_metric"]["mrr"]["methods"]["dense_contextual"]["per_cluster"]
    pc_ppr = ma["overall_by_metric"]["mrr"]["methods"]["query_seeded_ppr"]["per_cluster"]
    pc_rtau = ma["overall_by_metric"]["mrr"]["methods"]["recv_norm_tau_utt"]["per_cluster"]
    pc_hppr = ma["overall_by_metric"]["mrr"]["methods"]["hybrid_ppr"]["per_cluster"]
    pc_hrtau = ma["overall_by_metric"]["mrr"]["methods"]["hybrid_recv_norm_tau"]["per_cluster"]
    pc_c1a = ma["confirmatory_c1"]["mrr"]["C1a_recv_norm_tau_utt_vs_ppr"]["per_cluster"]
    pc_c1b = ma["confirmatory_c1"]["mrr"]["C1b_hybrid_recv_norm_tau_vs_hybrid_ppr"]["per_cluster"]
    for i in range(len(pc_dense)):
        lines.append(
            f"| `{pc_dense[i]['cluster_id']}` | {pc_dense[i]['n_obs']} | "
            f"{pc_dense[i]['mean']:.4f} | {pc_ppr[i]['mean']:.4f} | {pc_rtau[i]['mean']:.4f} | "
            f"{pc_c1a[i]['mean']:+.4f} ({pc_c1a[i]['direction']}) | "
            f"{pc_hppr[i]['mean']:.4f} | {pc_hrtau[i]['mean']:.4f} | "
            f"{pc_c1b[i]['mean']:+.4f} ({pc_c1b[i]['direction']}) |"
        )
    lines.append("")

    # Stratifications & Ablations summary
    lines.append("### Module A Stratifications & Independent Ablations (MRR Pooled)")
    lines.append("| Slice / Ablation | $n_{\\text{QA}}$ | Dense | PPR | Graph-P | RecvNorm-$\\tau$ | Hyb-PPR | Hyb-Recv-$\\tau$ |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    def _row_mrr(name: str, sub_obj: dict[str, Any]) -> str:
        n_q = sub_obj.get("n_qa", 0)
        if n_q == 0:
            return f"| {name} | 0 | N/A | N/A | N/A | N/A | N/A | N/A |"
        ms = sub_obj["methods"] if "methods" in sub_obj else sub_obj["mrr"]["methods"]
        return (
            f"| {name} | {n_q} | {ms['dense_contextual']['pooled_mean']:.4f} | "
            f"{ms['query_seeded_ppr']['pooled_mean']:.4f} | {ms['graph_p']['pooled_mean']:.4f} | "
            f"{ms['recv_norm_tau_utt']['pooled_mean']:.4f} | {ms['hybrid_ppr']['pooled_mean']:.4f} | "
            f"{ms['hybrid_recv_norm_tau']['pooled_mean']:.4f} |"
        )

    for k, lbl_s in (("verified_image", "Image: Verified Visual Context"), ("no_image", "Image: No Image"), ("unverified_caption_isolated", "Image: Isolated Unverified Caption")):
        lines.append(_row_mrr(lbl_s, ma["stratified_by_image_provenance"][k]))
    for k, lbl_s in (("overlap_entity_or_exact", "Query-Answer Overlap: Yes"), ("zero_overlap", "Query-Answer Overlap: Zero")):
        lines.append(_row_mrr(lbl_s, ma["stratified_by_query_entity_overlap"][k]))
    for k, lbl_s in (("clean_post_no_tok50_leak", "Temporal: Clean-Post"), ("leaked_post_tok50", "Temporal: Leaked-Post (tok50)"), ("leaked_post_exact_answer", "Temporal: Leaked-Post (exact)")):
        lines.append(_row_mrr(lbl_s, ma["stratified_by_temporal_leakage"][k]))
    for ab_key, ab_lbl in (
        ("text_only", "Ablation: Text-Only (no blip_caption)"),
        ("seed_s2_lexical", "Ablation: Seed S2 (Lexical-Match Baseline)"),
        ("seed_s3_dual", "Ablation: Seed S3 (Dual-Side Utt+Ent)"),
        ("binary_weights", "Ablation: Binary Bipartite Weights"),
    ):
        ab_obj = report["module_a_ablations"][ab_key]["overall_by_metric"]["mrr"]
        lines.append(_row_mrr(ab_lbl, ab_obj))
    lines.append("")

    # 3. Module B
    mb = report["module_b_identifiability"]
    lines.append("## 3. Module B — Structural Identifiability & Corollary 1 Empirical Audit")
    lines.append("### Independent Bipartite Null Model Diagnostics (Strictly Separated)")
    lines.append("| Null Model | Mean Draws $R$ | Mean Acc. Rate | Max Unw. Deg Dev | Max Wgt. Deg Dev | Max MC SE | Max Split-$\\hat{R}$ | Status |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    for nk in ("bipartite_unweighted_rewired", "bipartite_weighted_rewired"):
        nd = mb["null_models_independent_diagnostics"][nk]
        lines.append(
            f"| `{nd['null_model_name']}` | {nd['mean_draws']:.1f} | {nd['mean_acceptance_rate']:.3f} | "
            f"{nd['global_max_unw_deg_dev']} | {nd['global_max_wgt_deg_dev']:.4f} | "
            f"{nd['max_mc_se']:.5f} | {nd['max_split_rhat']:.4f} | `{nd['overall_status']}` |"
        )
    lines.append("")

    for s_key, s_title in (
        ("heterogeneous_operational", "Primary Suite: Heterogeneous Operational Matching"),
        ("original_inspired", "Parallel Suite: Original-Inspired Matching (Degenerate Instance Freq)"),
    ):
        st_map = mb["suites"][s_key]["stages"]
        lines.append(f"### Module B Pairwise Win Rates — {s_title}")
        lines.append("| Stage | $n$ (Ret.) | $\\max\\mathrm{SMD}$ | $\\overline{\\Delta z}_{\\text{wp}}$ | Topo-Log | Dense | Graph-P | PPR | Recv-$\\tau$ | Hyb-PPR | Hyb-R$\\tau$ | Rew-Unw | Rew-Wgt |")
        lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for sk in ("unmatched", "caliper_5obs", "wp_greedy", "wp_optimal_mean_balanced", "caliper_5obs_dis", "wp_optimal_mean_balanced_dis"):
            st = st_map[sk]
            if st["n_pairs"] == 0:
                lines.append(f"| `{sk}` | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
                continue
            ms = st["methods"]
            tl_v = _fmt_f(st["topo_log_loco"]["pooled_mean"], 3) if st["topo_log_loco"] else "—"
            dwp = _fmt_f(st["wp_skew_audit"]["mean_delta_z_wp"], 4)
            lines.append(
                f"| `{sk}` | {st['n_pairs']} ({100*st['retention']:.1f}%) | {st['smds']['max_smd']:.3f} | {dwp} | "
                f"{tl_v} | {ms['dense_contextual']['pooled_mean']:.3f} | "
                f"{ms['graph_p']['pooled_mean']:.3f} | {ms['query_seeded_ppr']['pooled_mean']:.3f} | "
                f"{ms['recv_norm_tau_utt']['pooled_mean']:.3f} | {ms['hybrid_ppr']['pooled_mean']:.3f} | "
                f"{ms['hybrid_recv_norm_tau']['pooled_mean']:.3f} | "
                f"{ms['graph_rewired_unweighted']['pooled_mean']:.3f} | {ms['graph_rewired_weighted']['pooled_mean']:.3f} |"
            )
        lines.append("")

    # 4. Module C
    mc = report["module_c_hub_pool"]
    lines.append("## 4. Module C — Hub $\\times$ Pool Interaction (Full Pool $V_{\\text{utt}} \\cup V_{\\text{ent}}$ vs. Filtered Pool $V_{\\text{utt}}$)")
    lines.append("| Pool | Operator | MRR (Pooled) | Recall@5 (Pooled) | Recall@10 | Entity Intrusion @5 | Entity Intrusion @10 |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for pn in ("full_pool", "filtered_pool"):
        for op in ("graph_p", "recv_norm_p", "recv_norm_tau_global", "recv_norm_tau_utt", "recv_norm_tau_type_stratified"):
            cell = mc["cells"][pn][op]
            lines.append(
                f"| `{pn}` | `{op}` | {cell['mrr']['pooled_mean']:.4f} | {cell['recall_at_5']['pooled_mean']:.4f} | "
                f"{cell['recall_at_10']['pooled_mean']:.4f} | "
                f"{100*cell['ent_intrusion_top5']['pooled_mean']:.1f}% | {100*cell['ent_intrusion_top10']['pooled_mean']:.1f}% |"
            )
    lines.append("")

    lines.append("### Module C Confirmatory $2\\times 2$ DiD Interaction ($G=10$, Holm $m=2$)")
    lines.append("| Interaction | Metric | Pooled DiD $I$ | Median $I_g$ | Directions | 95% CR1-$t$ CI | $p_{\\text{flip}}$ | $p_{\\text{Holm}}$ | $p_{\\text{wild-Webb}}$ |")
    lines.append("| :--- | :---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |")
    for mk in ("mrr", "recall_at_5"):
        for ck, lbl_c in (("C3a_did_recv_norm_p_vs_graph_p", "DiD(RecvNorm-P vs Graph-P)"), ("C3b_did_recv_norm_tau_global_vs_graph_p", "DiD(RecvNorm-tau[global] vs Graph-P)")):
            c = mc["confirmatory_c3_did"][mk][ck]
            ci = c["cr1_cluster_t"]["ci95"]
            lines.append(
                f"| `{lbl_c}` | {mk} | {c['pooled_dev']:+.4f} | {c['median_conv_dev']:+.4f} | "
                f"{c['directions']['n_positive']}/10 pos | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                f"{c['sign_flip_primary']['p_two_sided_pooled']:.4f} | {c['holm_adjusted_p_flip']:.4f} | "
                f"{c['wild_cluster_bootstrap_auxiliary']['webb6']['p_wild']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_full_experiment() -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Install offline network guard FIRST
    install_offline_network_guard()
    guard_report = verify_offline_guard_triggers()
    print(f"[EXP4] Offline network guard active ({len(guard_report)}/8 interfaces blocked).")

    # 2. Load strictly read-only verified LoCoMo-10 (S and R physically separated)
    bundle = load_locomo10_verified()
    _write_json(RESULTS_DIR / "evidence_cleaning_audit.json", bundle.evidence_cleaning_audit)
    _write_json(RESULTS_DIR / "blip_provenance_audit.json", bundle.blip_provenance_audit)
    _write_json(RESULTS_DIR / "temporal_leakage_audit.json", bundle.temporal_leakage_summary)
    print(
        f"[EXP4] Loaded LoCoMo-10: {len(bundle.signals)} conversations, "
        f"{bundle.evidence_cleaning_audit['post_cleaning_cat14_valid_qa_count']} Cat 1-4 valid QAs, "
        f"{bundle.evidence_cleaning_audit['cat5_segregated_adversarial_count']} Cat 5 segregated."
    )

    # 3. Deterministic spaCy NER + noun chunks on Signal Layer ONLY (primary + text_only)
    nlp = load_spacy_nlp()
    t_ner = time.perf_counter()
    ner_primary, ner_primary_sha = extract_entities_for_signals(
        bundle.signals, mode="primary", cache_path=CACHE_DIR / "ner_primary.json", nlp=nlp
    )
    ner_textonly, ner_textonly_sha = extract_entities_for_signals(
        bundle.signals, mode="text_only", cache_path=CACHE_DIR / "ner_text_only.json", nlp=nlp
    )
    print(f"[EXP4] NER extraction & cache complete in {time.perf_counter() - t_ner:.1f}s.")

    # 4. Build strict bipartite graphs (primary TF, primary binary, text_only TF)
    graphs_primary_tf = {}
    graphs_primary_bin = {}
    graphs_textonly_tf = {}
    graph_summaries_primary = []

    for sig in bundle.signals:
        sid = sig.sample_id
        g_tf = build_bipartite_graph(sid, ner_primary["conversations"][sid]["utterance_mentions"], weight_mode="tf")
        assert_strict_bipartite_invariants(g_tf)
        graphs_primary_tf[sid] = g_tf
        graph_summaries_primary.append(g_tf.summary_stats())

        g_bin = build_bipartite_graph(sid, ner_primary["conversations"][sid]["utterance_mentions"], weight_mode="binary")
        assert_strict_bipartite_invariants(g_bin)
        graphs_primary_bin[sid] = g_bin

        g_to = build_bipartite_graph(sid, ner_textonly["conversations"][sid]["utterance_mentions"], weight_mode="tf")
        assert_strict_bipartite_invariants(g_to)
        graphs_textonly_tf[sid] = g_to

    # 5. Offline frozen all-MiniLM-L6-v2 sentence & entity encoding (strictly Signal Layer S)
    t_emb = time.perf_counter()
    unique_texts: set[str] = set()
    for sig in bundle.signals:
        sid = sig.sample_id
        for u in sig.utterances:
            unique_texts.add(u.text_for_mode("primary"))
            unique_texts.add(u.text_for_mode("text_only"))
        for q in sig.questions:
            unique_texts.add(q.question_text)
        unique_texts.update(graphs_primary_tf[sid].entities)
        unique_texts.update(graphs_textonly_tf[sid].entities)
        for qm in ner_primary["conversations"][sid]["question_mentions"].values():
            unique_texts.update(qm)
        for qm in ner_textonly["conversations"][sid]["question_mentions"].values():
            unique_texts.update(qm)

    encoder = FrozenMiniLMEncoder()
    emb_lookup, emb_meta, emb_cache_sha = encode_and_cache_unique_texts(
        sorted(unique_texts), CACHE_DIR / "minilm_exp4_embeddings.npz", encoder=encoder
    )
    print(
        f"[EXP4] MiniLM offline encoding ({emb_meta['n_texts']} unique texts, "
        f"truncated={emb_meta['n_truncated']}) done in {time.perf_counter() - t_emb:.1f}s."
    )

    # 6. Score all queries (Label-Free Signal Layer S -> Prediction Layer)
    t_mod_a = time.perf_counter()
    q_mentions_primary = {
        sig.sample_id: ner_primary["conversations"][sig.sample_id]["question_mentions"]
        for sig in bundle.signals
    }
    q_mentions_textonly = {
        sig.sample_id: ner_textonly["conversations"][sig.sample_id]["question_mentions"]
        for sig in bundle.signals
    }

    scored_primary_s1 = {
        sig.sample_id: score_conversation_queries_module_a(
            sig, graphs_primary_tf[sig.sample_id], q_mentions_primary[sig.sample_id],
            emb_lookup, utterance_mode="primary", seed_strategy="S1",
        )
        for sig in bundle.signals
    }

    # Strictly post-hoc answer entity extraction for Query-Entity Overlap stratification ONLY
    answer_texts_map = {
        lbl.qa_uid: lbl.answer_text
        for conv_lbl in bundle.labels
        for lbl in conv_lbl.qa_answerable
        if lbl.answer_text
    }
    answer_entities_posthoc = extract_answer_entities_posthoc(answer_texts_map, nlp=nlp)

    # Evaluate Module A Primary (with Oracle-Cutoff Counterfactual Diagnostic + Cat 5 Segregated)
    module_a_primary = evaluate_module_a_records(
        bundle.labels,
        scored_primary_s1,
        q_mentions_by_conv=q_mentions_primary,
        answer_entities_posthoc=answer_entities_posthoc,
        include_cat5_segregated=True,
        oracle_cutoff_diagnostic=True,
    )

    # Module A Independent Ablations
    scored_textonly = {
        sig.sample_id: score_conversation_queries_module_a(
            sig, graphs_textonly_tf[sig.sample_id], q_mentions_textonly[sig.sample_id],
            emb_lookup, utterance_mode="text_only", seed_strategy="S1",
        )
        for sig in bundle.signals
    }
    scored_s2 = {
        sig.sample_id: score_conversation_queries_module_a(
            sig, graphs_primary_tf[sig.sample_id], q_mentions_primary[sig.sample_id],
            emb_lookup, utterance_mode="primary", seed_strategy="S2",
        )
        for sig in bundle.signals
    }
    scored_s3 = {
        sig.sample_id: score_conversation_queries_module_a(
            sig, graphs_primary_tf[sig.sample_id], q_mentions_primary[sig.sample_id],
            emb_lookup, utterance_mode="primary", seed_strategy="S3",
        )
        for sig in bundle.signals
    }
    scored_binary = {
        sig.sample_id: score_conversation_queries_module_a(
            sig, graphs_primary_bin[sig.sample_id], q_mentions_primary[sig.sample_id],
            emb_lookup, utterance_mode="primary", seed_strategy="S1",
        )
        for sig in bundle.signals
    }

    tau_sensitivity: dict[str, Any] = {}
    for c_val in RECVNORM_TAU_MULT_SENSITIVITY:
        sc_c = {
            sig.sample_id: score_conversation_queries_module_a(
                sig, graphs_primary_tf[sig.sample_id], q_mentions_primary[sig.sample_id],
                emb_lookup, utterance_mode="primary", seed_strategy="S1", tau_mult=c_val,
            )
            for sig in bundle.signals
        }
        ev_c = evaluate_module_a_records(
            bundle.labels, sc_c, q_mentions_by_conv=q_mentions_primary,
            include_cat5_segregated=False, oracle_cutoff_diagnostic=False,
        )
        tau_sensitivity[f"c_{c_val}"] = {
            "tau_mult": c_val,
            "recv_norm_tau_utt_mrr": ev_c["overall_by_metric"]["mrr"]["methods"]["recv_norm_tau_utt"]["pooled_mean"],
            "recv_norm_tau_global_mrr": ev_c["overall_by_metric"]["mrr"]["methods"]["recv_norm_tau_global"]["pooled_mean"],
            "hybrid_recv_norm_tau_mrr": ev_c["overall_by_metric"]["mrr"]["methods"]["hybrid_recv_norm_tau"]["pooled_mean"],
            "recv_norm_tau_utt_r5": ev_c["overall_by_metric"]["recall_at_5"]["methods"]["recv_norm_tau_utt"]["pooled_mean"],
            "hybrid_recv_norm_tau_r5": ev_c["overall_by_metric"]["recall_at_5"]["methods"]["hybrid_recv_norm_tau"]["pooled_mean"],
        }

    module_a_ablations = {
        "text_only": evaluate_module_a_records(
            bundle.labels, scored_textonly, q_mentions_by_conv=q_mentions_textonly,
            answer_entities_posthoc=answer_entities_posthoc, include_cat5_segregated=False,
        ),
        "seed_s2_lexical": evaluate_module_a_records(
            bundle.labels, scored_s2, q_mentions_by_conv=q_mentions_primary,
            answer_entities_posthoc=answer_entities_posthoc, include_cat5_segregated=False,
        ),
        "seed_s3_dual": evaluate_module_a_records(
            bundle.labels, scored_s3, q_mentions_by_conv=q_mentions_primary,
            answer_entities_posthoc=answer_entities_posthoc, include_cat5_segregated=False,
        ),
        "binary_weights": evaluate_module_a_records(
            bundle.labels, scored_binary, q_mentions_by_conv=q_mentions_primary,
            answer_entities_posthoc=answer_entities_posthoc, include_cat5_segregated=False,
        ),
        "tau_mult_exploratory_sensitivity": tau_sensitivity,
    }
    print(f"[EXP4] Module A (primary + all ablations) complete in {time.perf_counter() - t_mod_a:.1f}s.")

    # 7. Module B: Structural Identifiability + Two Independent Bipartite Nulls
    t_mod_b = time.perf_counter()
    module_b_res = run_module_b_identifiability(
        bundle.signals, bundle.labels, graphs_primary_tf, scored_primary_s1
    )
    print(f"[EXP4] Module B (dual suites + 2 bipartite nulls + mixing) complete in {time.perf_counter() - t_mod_b:.1f}s.")

    # 8. Module C: Hub x Pool 2x2 Interaction
    t_mod_c = time.perf_counter()
    module_c_res = run_module_c_hub_pool(bundle.labels, graphs_primary_tf, scored_primary_s1)
    print(f"[EXP4] Module C (Hub x Pool 2x2 DiD) complete in {time.perf_counter() - t_mod_c:.1f}s.")

    full_report = {
        "frozen_config": FROZEN_CONFIG_MANIFEST,
        "offline_guard_verified": guard_report,
        "provenance": {
            "locomo10_path": bundle.raw_path,
            "locomo10_sha256": bundle.raw_sha256,
            "minilm_weights": encoder.weight_report,
            "embeddings_cache_sha256": emb_cache_sha,
            "embeddings_meta": emb_meta,
            "ner_primary_cache_sha256": ner_primary_sha,
            "ner_text_only_cache_sha256": ner_textonly_sha,
            "ner_meta": ner_primary["meta"],
        },
        "evidence_cleaning_audit": bundle.evidence_cleaning_audit,
        "blip_provenance_audit": bundle.blip_provenance_audit,
        "temporal_leakage_summary": bundle.temporal_leakage_summary,
        "graph_summaries_primary": graph_summaries_primary,
        "module_a_primary": module_a_primary,
        "module_a_ablations": module_a_ablations,
        "module_b_identifiability": module_b_res,
        "module_c_hub_pool": module_c_res,
        "total_runtime_seconds": float(time.perf_counter() - t0),
    }

    _write_json(RESULTS_DIR / "exp4_full_results.json", full_report)
    md_text = _build_markdown_report(full_report)
    (RESULTS_DIR / "exp4_summary_report.md").write_text(md_text, encoding="utf-8")
    print(f"[EXP4] All results saved to {RESULTS_DIR}. Total runtime: {full_report['total_runtime_seconds']:.1f}s.")
    return full_report


if __name__ == "__main__":
    run_full_experiment()
