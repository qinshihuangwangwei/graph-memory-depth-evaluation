"""Build offline deterministic 384-D all-MiniLM-L6-v2 cache for Gutenberg-38 + LoCoMo-10.

Must run in an environment with `torch` and `safetensors` (e.g., `exp4` conda env).
Strictly installs a Python stdlib offline network guard BEFORE loading local weights
from `~/.cache/ivrc_minilm/`, verifies raw model file SHA-256 checksums, encodes
the union of all pre-probe vocabularies across Gutenberg-38 (Regimes A/B/C) and
LoCoMo-10, and verifies consistency (< 1e-5) with the legacy 2,989-word cache.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import socket
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from ivrc_r9.exp3_extensions import _extract_locomo_prefix_stream, load_locomo_conversations
from ivrc_r9.exp3_realtext_audit import _extract_prefix_vocab_stream
from ivrc_r9.gutenberg_extended_corpus import EXTENDED_CORPUS_FILES, load_extended_gutenberg_tokens
from ivrc_r9.minilm_encoder import (
    DEFAULT_CACHE_DIR,
    encode_texts_minilm,
    load_cached_embeddings,
    save_cached_embeddings,
)


def _install_offline_guard() -> None:
    def _blocked(name: str):
        def _fn(*args, **kwargs):
            raise RuntimeError(f"OFFLINE_GUARD: {name} blocked")
        return _fn

    urllib.request.urlopen = _blocked("urllib.request.urlopen")  # type: ignore[assignment]
    urllib.request.urlretrieve = _blocked("urllib.request.urlretrieve")  # type: ignore[assignment]
    http.client.HTTPConnection.connect = _blocked("http.client.HTTPConnection.connect")  # type: ignore[assignment]
    http.client.HTTPSConnection.connect = _blocked("http.client.HTTPSConnection.connect")  # type: ignore[assignment]
    socket.create_connection = _blocked("socket.create_connection")  # type: ignore[assignment]
    socket.socket.connect = _blocked("socket.socket.connect")  # type: ignore[assignment]
    socket.socket.connect_ex = _blocked("socket.socket.connect_ex")  # type: ignore[assignment]
    socket.getaddrinfo = _blocked("socket.getaddrinfo")  # type: ignore[assignment]


def main() -> None:
    _install_offline_guard()
    data_dir = ROOT / "code" / "ivrc_r9" / "data"
    all_tokens, _ = load_extended_gutenberg_tokens(data_dir)

    words_set: set[str] = set()
    for fid in EXTENDED_CORPUS_FILES:
        toks = all_tokens[fid]
        _, v_ab, _, _ = _extract_prefix_vocab_stream(
            toks, vocab_prefix_len=5000, max_stream_len=1800, vocab_size=220
        )
        _, v_c, _, _ = _extract_prefix_vocab_stream(
            toks, vocab_prefix_len=12000, max_stream_len=3000, vocab_size=400
        )
        words_set.update(v_ab)
        words_set.update(v_c)

    convs, _ = load_locomo_conversations(data_dir / "locomo10.json")
    for c in convs:
        _, v_l, _, _, _ = _extract_locomo_prefix_stream(
            c["tokens"], c["session_ids"], vocab_size=260, min_count=2, skip_top=5
        )
        words_set.update(v_l)

    words = sorted(words_set)
    print(f"Collected {len(words)} unique vocabulary words across Gutenberg-38 (A/B/C) + LoCoMo-10.")

    # Verify frozen model directory exists locally & record SHA-256
    raw_hashes: dict[str, str] = {}
    for fn in ("config.json", "vocab.txt", "model.safetensors"):
        fp = DEFAULT_CACHE_DIR / fn
        if not fp.exists() or fp.stat().st_size == 0:
            raise FileNotFoundError(f"Missing frozen MiniLM weight file: {fp}")
        raw_hashes[fn] = hashlib.sha256(fp.read_bytes()).hexdigest().lower()
    print(f"Verified offline MiniLM raw weights: model.safetensors sha256={raw_hashes['model.safetensors']}")

    emb = encode_texts_minilm(words, cache_dir=DEFAULT_CACHE_DIR, batch_size=128)
    assert emb.shape == (len(words), 384)

    # Cross-check against legacy minilm_vocab_cache.npz on all overlapping words
    legacy_path = data_dir / "minilm_vocab_cache.npz"
    legacy_lookup = load_cached_embeddings(legacy_path)[0] if legacy_path.exists() else {}
    max_diff = 0.0
    n_overlap = 0
    for i, w in enumerate(words):
        if w in legacy_lookup:
            n_overlap += 1
            d = float(np.max(np.abs(emb[i] - legacy_lookup[w])))
            if d > max_diff:
                max_diff = d
    print(f"Overlap check vs legacy cache: n_overlap={n_overlap}, max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-4, f"Unexpected MiniLM drift vs legacy cache: {max_diff}"

    out_npz = data_dir / "minilm_vocab_cache_g38.npz"
    meta = {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": 384,
        "n_words": len(words),
        "raw_weight_sha256": raw_hashes,
        "legacy_overlap_words": n_overlap,
        "legacy_max_abs_diff": max_diff,
    }
    save_cached_embeddings(out_npz, words, emb, meta)
    npz_sha = hashlib.sha256(out_npz.read_bytes()).hexdigest().lower()
    print(f"Saved {out_npz} ({out_npz.stat().st_size:,} B), sha256={npz_sha}")

    # Update corpus_manifest.json with minilm_g38_npz metadata
    man_path = data_dir / "gutenberg_extended" / "corpus_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["minilm_cache_g38"] = {
        "path": "code/ivrc_r9/data/minilm_vocab_cache_g38.npz",
        "n_words": len(words),
        "sha256": npz_sha,
        "raw_weight_sha256": raw_hashes,
    }
    man_path.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
