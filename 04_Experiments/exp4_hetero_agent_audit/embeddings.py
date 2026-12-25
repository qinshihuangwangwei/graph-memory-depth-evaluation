"""Strictly offline frozen `sentence-transformers/all-MiniLM-L6-v2` sentence encoder.

Implementation details:
- Pure PyTorch + safetensors exact 6-layer BERT/MiniLM forward pass with official
  WordPiece tokenization (`vocab.txt`), attention-masked mean pooling, and L2 unit
  normalization (384-D).
- Reuses existing local frozen weights at `~/.cache/ivrc_minilm`, verifying ALL THREE
  files (`config.json`, `vocab.txt`, `model.safetensors`) against full 64-char SHA-256.
- NEVER downloads from the network; compatible with active offline network guard.
- Uses `max_len = 256` (matching sentence-transformers/all-MiniLM-L6-v2 default
  `max_seq_length=256`; covers 100% of LoCoMo-10 utterances & queries with 0 truncation).
"""
from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

from exp4_hetero_agent_audit.config import (
    EXPECTED_MINILM_SHA256,
    MINILM_CACHE_DIR,
    MINILM_MAX_LEN,
    sha256_file,
    verify_frozen_minilm_weights_strict,
)


class WordPieceTokenizer:
    """Exact BERT uncased WordPiece tokenizer using official frozen vocab.txt."""

    def __init__(self, vocab_path: Path):
        self.vocab: dict[str, int] = {}
        with vocab_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                tok = line.rstrip("\r\n")
                self.vocab[tok] = idx
        self.cls_id = self.vocab["[CLS]"]
        self.sep_id = self.vocab["[SEP]"]
        self.unk_id = self.vocab["[UNK]"]
        self.pad_id = self.vocab["[PAD]"]

    @staticmethod
    def _strip_accents(text: str) -> str:
        nfd = unicodedata.normalize("NFD", text)
        return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")

    @staticmethod
    def _is_punctuation(ch: str) -> bool:
        cp = ord(ch)
        if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
            return True
        return unicodedata.category(ch).startswith("P")

    def _basic_tokenize(self, text: str) -> list[str]:
        text = self._strip_accents(text.lower().strip())
        out: list[str] = []
        buf: list[str] = []
        for ch in text:
            if ch.isspace():
                if buf:
                    out.append("".join(buf))
                    buf = []
            elif self._is_punctuation(ch):
                if buf:
                    out.append("".join(buf))
                    buf = []
                out.append(ch)
            else:
                buf.append(ch)
        if buf:
            out.append("".join(buf))
        return out

    def _wordpiece(self, token: str) -> list[int]:
        if len(token) > 100:
            return [self.unk_id]
        sub_ids: list[int] = []
        start = 0
        n = len(token)
        while start < n:
            end = n
            cur_id = None
            while start < end:
                substr = token[start:end]
                if start > 0:
                    substr = "##" + substr
                if substr in self.vocab:
                    cur_id = self.vocab[substr]
                    break
                end -= 1
            if cur_id is None:
                return [self.unk_id]
            sub_ids.append(cur_id)
            start = end
        return sub_ids

    def encode(self, text: str, max_len: int = MINILM_MAX_LEN) -> tuple[list[int], bool]:
        """Return (token_ids, was_truncated)."""
        ids = [self.cls_id]
        truncated = False
        for tok in self._basic_tokenize(text):
            ids.extend(self._wordpiece(tok))
            if len(ids) >= max_len - 1:
                if len(ids) > max_len - 1:
                    truncated = True
                ids = ids[: max_len - 1]
                break
        ids.append(self.sep_id)
        return ids, truncated


class FrozenMiniLMEncoder:
    """Strictly offline deterministic all-MiniLM-L6-v2 sentence encoder."""

    def __init__(
        self,
        cache_dir: Path = MINILM_CACHE_DIR,
        expected_hashes: dict[str, str] = EXPECTED_MINILM_SHA256,
        max_len: int = MINILM_MAX_LEN,
        num_threads: int = 4,
    ):
        import torch
        from safetensors.torch import load_file

        self.weight_report = verify_frozen_minilm_weights_strict(cache_dir, expected_hashes)
        self.max_len = int(max_len)
        torch.set_num_threads(num_threads)

        cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
        self.tok = WordPieceTokenizer(cache_dir / "vocab.txt")
        sd = load_file(str(cache_dir / "model.safetensors"), device="cpu")

        def _get(key: str):
            if key in sd:
                return sd[key]
            if f"bert.{key}" in sd:
                return sd[f"bert.{key}"]
            raise KeyError(f"Weight key not found: {key}")

        self.n_layers = int(cfg["num_hidden_layers"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.hidden = int(cfg["hidden_size"])
        self.head_dim = self.hidden // self.n_heads
        self.eps = float(cfg.get("layer_norm_eps", 1e-12))

        self.w_word = _get("embeddings.word_embeddings.weight")
        self.w_pos = _get("embeddings.position_embeddings.weight")
        self.w_tt = _get("embeddings.token_type_embeddings.weight")
        self.emb_ln_w = _get("embeddings.LayerNorm.weight")
        self.emb_ln_b = _get("embeddings.LayerNorm.bias")

        self.layers = []
        for i in range(self.n_layers):
            p = f"encoder.layer.{i}"
            self.layers.append({
                "q_w": _get(f"{p}.attention.self.query.weight"),
                "q_b": _get(f"{p}.attention.self.query.bias"),
                "k_w": _get(f"{p}.attention.self.key.weight"),
                "k_b": _get(f"{p}.attention.self.key.bias"),
                "v_w": _get(f"{p}.attention.self.value.weight"),
                "v_b": _get(f"{p}.attention.self.value.bias"),
                "ao_w": _get(f"{p}.attention.output.dense.weight"),
                "ao_b": _get(f"{p}.attention.output.dense.bias"),
                "aln_w": _get(f"{p}.attention.output.LayerNorm.weight"),
                "aln_b": _get(f"{p}.attention.output.LayerNorm.bias"),
                "i_w": _get(f"{p}.intermediate.dense.weight"),
                "i_b": _get(f"{p}.intermediate.dense.bias"),
                "o_w": _get(f"{p}.output.dense.weight"),
                "o_b": _get(f"{p}.output.dense.bias"),
                "oln_w": _get(f"{p}.output.LayerNorm.weight"),
                "oln_b": _get(f"{p}.output.LayerNorm.bias"),
            })

    def encode(self, texts: list[str], *, batch_size: int = 128) -> tuple[np.ndarray, int]:
        """Encode texts to L2-unit-normalized float64 vectors of shape (N, 384).

        Returns (embeddings, n_truncated).
        """
        import torch
        import torch.nn.functional as F

        if not texts:
            return np.zeros((0, self.hidden), dtype=np.float64), 0

        encoded = [self.tok.encode(t, max_len=self.max_len) for t in texts]
        all_ids = [x[0] for x in encoded]
        n_trunc = sum(1 for x in encoded if x[1])

        out_chunks: list[np.ndarray] = []
        scale = 1.0 / math.sqrt(self.head_dim)

        with torch.no_grad():
            for start in range(0, len(all_ids), batch_size):
                batch = all_ids[start : start + batch_size]
                bsz = len(batch)
                max_l = max(len(x) for x in batch)
                inp = torch.full((bsz, max_l), self.tok.pad_id, dtype=torch.long)
                mask = torch.zeros((bsz, max_l), dtype=torch.float32)
                for bi, seq in enumerate(batch):
                    inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    mask[bi, : len(seq)] = 1.0

                pos_ids = torch.arange(max_l, dtype=torch.long).unsqueeze(0).expand(bsz, max_l)
                tt_ids = torch.zeros_like(inp)
                x = F.embedding(inp, self.w_word) + F.embedding(pos_ids, self.w_pos) + F.embedding(tt_ids, self.w_tt)
                x = F.layer_norm(x, (self.hidden,), self.emb_ln_w, self.emb_ln_b, self.eps)

                attn_bias = (1.0 - mask[:, None, None, :]) * -1e4

                for ly in self.layers:
                    q = F.linear(x, ly["q_w"], ly["q_b"]).view(bsz, max_l, self.n_heads, self.head_dim).transpose(1, 2)
                    k = F.linear(x, ly["k_w"], ly["k_b"]).view(bsz, max_l, self.n_heads, self.head_dim).transpose(1, 2)
                    v = F.linear(x, ly["v_w"], ly["v_b"]).view(bsz, max_l, self.n_heads, self.head_dim).transpose(1, 2)
                    scores = torch.matmul(q, k.transpose(-1, -2)) * scale + attn_bias
                    probs = torch.softmax(scores, dim=-1)
                    ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, max_l, self.hidden)
                    ao = F.linear(ctx, ly["ao_w"], ly["ao_b"])
                    x = F.layer_norm(x + ao, (self.hidden,), ly["aln_w"], ly["aln_b"], self.eps)

                    inter = F.gelu(F.linear(x, ly["i_w"], ly["i_b"]))
                    out = F.linear(inter, ly["o_w"], ly["o_b"])
                    x = F.layer_norm(x + out, (self.hidden,), ly["oln_w"], ly["oln_b"], self.eps)

                m_exp = mask.unsqueeze(-1)
                pooled = (x * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1e-9)
                pooled = F.normalize(pooled, p=2, dim=1)
                out_chunks.append(pooled.cpu().numpy().astype(np.float64))

        return np.vstack(out_chunks), n_trunc


def encode_and_cache_unique_texts(
    unique_texts: list[str],
    cache_npz: Path,
    *,
    encoder: FrozenMiniLMEncoder | None = None,
    batch_size: int = 128,
) -> tuple[dict[str, np.ndarray], dict[str, Any], str]:
    """Encode unique strings (utterances, queries, entities) and cache to .npz with SHA-256."""
    sorted_texts = sorted(set(unique_texts))

    if cache_npz.exists():
        data = np.load(cache_npz, allow_pickle=False)
        cached_texts = [str(t) for t in data["texts"].tolist()]
        if cached_texts == sorted_texts:
            mat = np.asarray(data["embeddings"], dtype=np.float64)
            meta = json.loads(str(data["meta_json"].item()))
            return {t: mat[i] for i, t in enumerate(cached_texts)}, meta, sha256_file(cache_npz)

    if encoder is None:
        encoder = FrozenMiniLMEncoder()

    mat, n_trunc = encoder.encode(sorted_texts, batch_size=batch_size)
    meta = {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "max_len": encoder.max_len,
        "dim": int(mat.shape[1]),
        "n_texts": len(sorted_texts),
        "n_truncated": int(n_trunc),
        "weight_hashes": {k: v["sha256"] for k, v in encoder.weight_report.items()},
    }
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_npz,
        texts=np.array(sorted_texts, dtype=object).astype(str),
        embeddings=mat.astype(np.float32),
        meta_json=np.array(json.dumps(meta, sort_keys=True)),
    )
    actual_sha = sha256_file(cache_npz)
    # Reload float32 -> float64 so in-memory matches cached precision identically
    data = np.load(cache_npz, allow_pickle=False)
    mat_loaded = np.asarray(data["embeddings"], dtype=np.float64)
    return {t: mat_loaded[i] for i, t in enumerate(sorted_texts)}, meta, actual_sha
