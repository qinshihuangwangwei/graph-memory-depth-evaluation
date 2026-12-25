"""Tests for Experiment 3 Gutenberg-38 expansion, G > 20 MC sign-flip, and LoCoMo MB-WP*."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from ivrc_r9.cluster_stats import (  # noqa: E402
    DEFAULT_MC_SIGNFLIP_REPS,
    DEFAULT_MC_SIGNFLIP_SEED,
    EXACT_SIGNFLIP_MAX_G,
    _cluster_signflip_test,
    summarize_probe_slice_cluster,
)
from ivrc_r9.gutenberg_extended_corpus import EXTENDED_CORPUS_FILES, EXTENDED_PG_BOOKS  # noqa: E402

MANIFEST_PATH = ROOT / "code" / "ivrc_r9" / "data" / "gutenberg_extended" / "corpus_manifest.json"
MINILM_G38_PATH = ROOT / "code" / "ivrc_r9" / "data" / "minilm_vocab_cache_g38.npz"
SUMMARY_PATH = ROOT / "Neurocomputing" / "results" / "exp3_g38" / "exp3_g38_summary.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def test_cluster_signflip_hybrid_threshold_and_determinism() -> None:
    assert EXACT_SIGNFLIP_MAX_G == 20
    assert DEFAULT_MC_SIGNFLIP_REPS == 100_000
    assert DEFAULT_MC_SIGNFLIP_SEED == 20261209

    # G = 10 <= 20 uses exact 2^10 = 1024 enumeration
    d_exact = np.ones(10, dtype=np.float64)
    res_exact = _cluster_signflip_test(d_exact)
    assert res_exact["mode"] == "exact_enum_1024"
    assert res_exact["n_perm"] == 1024
    assert res_exact["seed"] is None
    assert res_exact["p_two_sided"] == pytest.approx(2.0 / 1024.0)
    assert res_exact["min_achievable_p_two_sided"] == pytest.approx(2.0 / 1024.0)

    # G = 20 still uses exact enumeration
    d_20 = np.ones(20, dtype=np.float64)
    res_20 = _cluster_signflip_test(d_20)
    assert res_20["mode"] == f"exact_enum_{1 << 20}"
    assert res_20["seed"] is None

    # G = 33 > 20 switches to fixed-seed MC B = 100,000 with (c+1)/(B+1) correction
    d_mc = np.ones(33, dtype=np.float64)
    res_mc_a = _cluster_signflip_test(d_mc)
    res_mc_b = _cluster_signflip_test(d_mc)
    assert res_mc_a["mode"] == "mc_100000"
    assert res_mc_a["n_perm"] == 100_000
    assert res_mc_a["seed"] == 20261209
    assert res_mc_a["p_two_sided"] == res_mc_b["p_two_sided"]
    assert res_mc_a["p_two_sided"] == pytest.approx(1.0 / 100_001.0)
    assert res_mc_a["min_achievable_p_two_sided"] == pytest.approx(1.0 / 100_001.0)


def test_cluster_tost_equivalence_power_at_g38() -> None:
    # Balanced clusters centered at 0.50 with G=38 must clear +/- 0.05 dual-CI TOST
    clusters = [f"c_{g:02d}" for g in range(38) for _ in range(20)]
    vals = [1.0 if ((g + i) % 2 == 0) else 0.0 for g in range(38) for i in range(20)]
    out = summarize_probe_slice_cluster(clusters, vals)
    assert out["g_eff"] == 38
    assert out["primary_signflip_H0_sym"]["mode"] == "mc_100000"
    assert out["tost_primary_005"]["boot_90ci_inside"] is True
    assert out["tost_primary_005"]["cluster_t_90ci_inside"] is True
    assert "Equivalent" in out["tost_primary_005"]["status"]


def test_gutenberg_extended_manifest_dedup_and_sha256() -> None:
    assert len(EXTENDED_PG_BOOKS) == 26
    assert len(EXTENDED_CORPUS_FILES) == 38
    pg_ids = [b[0] for b in EXTENDED_PG_BOOKS]
    authors = [b[2] for b in EXTENDED_PG_BOOKS]
    assert len(set(pg_ids)) == 26
    assert len(set(authors)) == 26

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["n_nltk_total"] == 18
    assert manifest["n_nltk_evaluated"] == 12
    assert manifest["n_pg_extended"] == 26
    assert manifest["n_total_evaluated"] == 38
    assert manifest["n_total_tfidf_pool"] == 44
    assert manifest["deduplication"]["unique_sha256_count"] == 44
    assert manifest["deduplication"]["max_5gram_jaccard_new_vs_nltk18"] == 0.0
    assert manifest["deduplication"]["max_5gram_jaccard_within_new26"] < 0.01

    ext_dir = MANIFEST_PATH.parent
    pg_entries = [b for b in manifest["books"] if b["source"] == "project_gutenberg"]
    assert len(pg_entries) == 26
    for entry in pg_entries:
        fpath = ext_dir / entry["book_id"]
        assert fpath.exists(), f"Missing PG novel {fpath}"
        assert _sha256_file(fpath) == entry["sha256"]


def test_minilm_g38_cache_integrity() -> None:
    assert MINILM_G38_PATH.exists()
    cache_sha = _sha256_file(MINILM_G38_PATH)
    assert cache_sha == "ee06b668ff173285382bf4e2f546d843dfee74ca04ec60f172e9b93bcfc0d355"
    with np.load(MINILM_G38_PATH, allow_pickle=False) as z:
        words = z["words"]
        emb = z["embeddings"]
        assert len(words) == 5020
        assert emb.shape == (5020, 384)
        norms = np.linalg.norm(emb.astype(np.float64), axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)


def test_exp3_g38_summary_protocol_and_findings() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["corpus_manifest_sha256"] == _sha256_file(MANIFEST_PATH)
    assert summary["minilm_g38_npz_sha256"] == _sha256_file(MINILM_G38_PATH)

    meta = summary["regime_metadata"]
    assert meta["gutenberg_a"]["g_evaluated"] == 38
    assert meta["gutenberg_b"]["g_evaluated"] == 38
    assert meta["gutenberg_c"]["g_evaluated"] == 33
    excl = meta["gutenberg_c"]["excluded_books"]
    assert len(excl) == 5
    for item in excl:
        assert item["max_raw_pos"] < item["cut_vocab"] == 6000

    # Regime C 5-obs: all 4 pure graphs Holm-significant; WP* clears all 4
    c_5 = summary["datasets"]["gutenberg_c"]["matched_5obs"]["methods"]
    c_wp = summary["datasets"]["gutenberg_c"]["matched_wp_050_L3"]["methods"]
    for m in ("graph_p", "graph_ppr", "graph_recv", "graph_recv_tau"):
        assert c_5[m]["primary_signflip_H0_sym"]["mode"] == "mc_100000"
        assert c_5[m]["multiplicity"]["table5_gutenberg_tfidf_primary"]["within_slice_holm_signflip"] < 0.001
        assert c_wp[m]["multiplicity"]["table5_gutenberg_tfidf_primary"]["within_slice_holm_signflip"] > 0.5

    # Regime B WP*: all 4 pure graphs pass dual-CI TOST (+/-0.05)
    b_wp = summary["datasets"]["gutenberg_b"]["matched_wp_050_L3"]["methods"]
    for m in ("graph_p", "graph_ppr", "graph_recv", "graph_recv_tau"):
        assert b_wp[m]["tost_primary_005"]["boot_90ci_inside"] is True
        assert b_wp[m]["tost_primary_005"]["cluster_t_90ci_inside"] is True
        assert "Equivalent" in b_wp[m]["tost_primary_005"]["status"]

    # LoCoMo-10 with-replacement Mean-Balanced WP*
    mb = summary["locomo_mean_balanced_wp"]
    assert mb["n_wp"] == 247
    assert mb["pool_diagnostics"]["n_singleton_locked"] == 97
    assert mb["pool_diagnostics"]["n_flexible_ge2"] == 150
    full = mb["full_with_replacement"]
    assert abs(full["mean_delta_z_wp"]) < 0.006
    for m in ("graph_p", "graph_ppr", "graph_recv", "graph_recv_tau"):
        assert full["methods"][m]["multiplicity"]["table6_locomo10"]["within_slice_holm_signflip"] >= 0.2
    assert mb["flexible_ge2_subset"]["mean_delta_z_wp"] < -0.02
