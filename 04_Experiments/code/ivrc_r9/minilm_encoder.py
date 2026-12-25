"""Deterministic frozen `sentence-transformers/all-MiniLM-L6-v2` encoder.

Pure PyTorch + safetensors implementation of the standard 6-layer BERT/MiniLM
encoder with official WordPiece tokenization, attention-masked mean pooling,
and L2 unit normalization (384-D). Requires zero `transformers` or
`sentence-transformers` runtime wrappers and zero in-corpus fine-tuning.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import unicodedata
import urllib.request

import numpy as np

HF_BASE = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"
MODEL_FILES = ("config.json", "vocab.txt", "model.safetensors")
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "ivrc_minilm"


def ensure_minilm_files(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, Path]:
    """Download official all-MiniLM-L6-v2 weights & vocab if not already cached."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fn in MODEL_FILES:
        dst = cache_dir / fn
        if not dst.exists() or dst.stat().st_size == 0:
            url = f"{HF_BASE}/{fn}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                dst.write_bytes(resp.read())
        paths[fn] = dst
    return paths


def minilm_file_hashes(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, str]:
    paths = ensure_minilm_files(cache_dir)
    return {
        fn: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        for fn, p in paths.items()
    }


class WordPieceTokenizer:
    """Minimal exact BERT uncased WordPiece tokenizer using official vocab.txt."""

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

    def encode(self, text: str, max_len: int = 128) -> list[int]:
        ids = [self.cls_id]
        for tok in self._basic_tokenize(text):
            ids.extend(self._wordpiece(tok))
            if len(ids) >= max_len - 1:
                ids = ids[: max_len - 1]
                break
        ids.append(self.sep_id)
        return ids


def encode_texts_minilm(texts: list[str], *, cache_dir: Path = DEFAULT_CACHE_DIR,
                        batch_size: int = 128) -> np.ndarray:
    """Compute frozen L2-normalized 384-D all-MiniLM-L6-v2 embeddings."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    paths = ensure_minilm_files(cache_dir)
    cfg = json.loads(paths["config.json"].read_text(encoding="utf-8"))
    tok = WordPieceTokenizer(paths["vocab.txt"])
    sd = load_file(str(paths["model.safetensors"]), device="cpu")

    # Handle optional 'bert.' prefix in safetensors keys
    def _get(key: str):
        if key in sd:
            return sd[key]
        if f"bert.{key}" in sd:
            return sd[f"bert.{key}"]
        raise KeyError(f"Weight key not found: {key}")

    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    hidden = int(cfg["hidden_size"])
    head_dim = hidden // n_heads
    eps = float(cfg.get("layer_norm_eps", 1e-12))

    w_word = _get("embeddings.word_embeddings.weight")
    w_pos = _get("embeddings.position_embeddings.weight")
    w_tt = _get("embeddings.token_type_embeddings.weight")
    emb_ln_w = _get("embeddings.LayerNorm.weight")
    emb_ln_b = _get("embeddings.LayerNorm.bias")

    layers = []
    for i in range(n_layers):
        p = f"encoder.layer.{i}"
        layers.append({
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

    all_ids = [tok.encode(t) for t in texts]
    out_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(all_ids), batch_size):
            batch = all_ids[start : start + batch_size]
            bsz = len(batch)
            max_l = max(len(x) for x in batch)
            inp = torch.full((bsz, max_l), tok.pad_id, dtype=torch.long)
            mask = torch.zeros((bsz, max_l), dtype=torch.float32)
            for bi, seq in enumerate(batch):
                inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask[bi, : len(seq)] = 1.0

            pos_ids = torch.arange(max_l, dtype=torch.long).unsqueeze(0).expand(bsz, max_l)
            tt_ids = torch.zeros_like(inp)
            x = F.embedding(inp, w_word) + F.embedding(pos_ids, w_pos) + F.embedding(tt_ids, w_tt)
            x = F.layer_norm(x, (hidden,), emb_ln_w, emb_ln_b, eps)

            attn_bias = (1.0 - mask[:, None, None, :]) * -1e4
            scale = 1.0 / math.sqrt(head_dim)

            for ly in layers:
                q = F.linear(x, ly["q_w"], ly["q_b"]).view(bsz, max_l, n_heads, head_dim).transpose(1, 2)
                k = F.linear(x, ly["k_w"], ly["k_b"]).view(bsz, max_l, n_heads, head_dim).transpose(1, 2)
                v = F.linear(x, ly["v_w"], ly["v_b"]).view(bsz, max_l, n_heads, head_dim).transpose(1, 2)
                scores = torch.matmul(q, k.transpose(-1, -2)) * scale + attn_bias
                probs = torch.softmax(scores, dim=-1)
                ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, max_l, hidden)
                ao = F.linear(ctx, ly["ao_w"], ly["ao_b"])
                x = F.layer_norm(x + ao, (hidden,), ly["aln_w"], ly["aln_b"], eps)

                inter = F.gelu(F.linear(x, ly["i_w"], ly["i_b"]))
                out = F.linear(inter, ly["o_w"], ly["o_b"])
                x = F.layer_norm(x + out, (hidden,), ly["oln_w"], ly["oln_b"], eps)

            # Mean pooling over non-padding tokens + L2 normalization
            m_exp = mask.unsqueeze(-1)
            pooled = (x * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1e-9)
            pooled = F.normalize(pooled, p=2, dim=1)
            out_chunks.append(pooled.cpu().numpy().astype(np.float64))

    return np.vstack(out_chunks) if out_chunks else np.zeros((0, hidden), dtype=np.float64)


def load_cached_embeddings(cache_npz: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Load offline deterministic vocabulary embedding lookup table (.npz)."""
    data = np.load(cache_npz, allow_pickle=False)
    words = [str(w) for w in data["words"].tolist()]
    mat = np.asarray(data["embeddings"], dtype=np.float64)
    meta = json.loads(str(data["meta_json"].item()))
    return {w: mat[i] for i, w in enumerate(words)}, meta


def save_cached_embeddings(cache_npz: Path, words: list[str], embeddings: np.ndarray,
                           meta: dict) -> None:
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_npz,
        words=np.array(words, dtype=str),
        embeddings=np.asarray(embeddings, dtype=np.float32),
        meta_json=np.array(json.dumps(meta, sort_keys=True)),
    )
