"""Task 2 preparation & E5-small-v2 encoding for LongMemEval-M.
Replicates unified/prepare.py and unified/encode.py verbatim using streaming JSON
parsing (peak RAM < 300 MB) and GPU FP32 parity-verified encoding.
"""
from __future__ import annotations

import argparse
import datetime
import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np

sys.dont_write_bytecode = True

SUP_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parents[2]
CACHE_DIR = SUP_ROOT / "_raw_cache"
E5_MODEL_DIR = Path(os.environ.get("E5_MODEL_DIR", str(CACHE_DIR / "e5_small_v2")))

LMM_SHA256 = "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f"
E5_HASHES = {
    "config.json": "5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1",
}


def iter_json_array_items(path: Path, buf_size: int = 4 * 1024 * 1024) -> Iterator[dict]:
    """Stream top-level JSON objects from a massive JSON array with minimal RAM."""
    dec = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as f:
        buf = ""
        in_array = False
        while True:
            chunk = f.read(buf_size)
            if not chunk:
                break
            buf += chunk
            pos = 0
            n = len(buf)
            if not in_array:
                while pos < n and buf[pos].isspace():
                    pos += 1
                if pos < n:
                    assert buf[pos] == "[", f"Expected JSON array start, got {buf[pos]!r}"
                    pos += 1
                    in_array = True
            while in_array:
                while pos < n and (buf[pos].isspace() or buf[pos] == ","):
                    pos += 1
                if pos >= n:
                    break
                if buf[pos] == "]":
                    return
                try:
                    obj, end = dec.raw_decode(buf, pos)
                    yield obj
                    pos = end
                except json.JSONDecodeError:
                    break
            buf = buf[pos:]

        # Drain remainder after EOF
        pos = 0
        n = len(buf)
        while in_array:
            while pos < n and (buf[pos].isspace() or buf[pos] == ","):
                pos += 1
            if pos >= n or buf[pos] == "]":
                return
            obj, end = dec.raw_decode(buf, pos)
            yield obj
            pos = end


def stamp(s: str) -> datetime.datetime:
    return datetime.datetime.strptime(s, "%Y/%m/%d (%a) %H:%M")


def stage_prepare() -> None:
    """Stream-parse LongMemEval-M and deduplicate texts matching unified/prepare.py."""
    t0 = time.time()
    lmm_path = CACHE_DIR / "longmemeval_m_cleaned.json"
    assert lmm_path.exists(), f"Missing {lmm_path}"

    # Verify SHA-256 first
    h_file = hashlib.sha256()
    with lmm_path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h_file.update(b)
    digest = h_file.hexdigest().lower()
    assert digest == LMM_SHA256, f"SHA-256 mismatch: {digest} != {LMM_SHA256}"
    print(f"Verified longmemeval_m_cleaned.json sha256={digest} ({time.time()-t0:.1f}s)", flush=True)

    # Read exact 458 LongMemEval-S uids (strictly read-only)
    lm_npz_path = EXP_DIR / "unified" / "data" / "LM.npz"
    with np.load(lm_npz_path, allow_pickle=False) as lm_data:
        lmes_458_uids = {str(x) for x in lm_data["uid"].tolist()}
    assert len(lmes_458_uids) == 458

    # Deduplicate (kind, string) using content hash + collision guard, writing JSONL incrementally
    text_idx_by_hash: dict[str, int] = {}
    texts_jsonl = CACHE_DIR / "lmm_unique_texts.jsonl"
    rows = []
    n_raw = 0
    n_abs = 0
    n_raw_dup_items = 0
    n_dup_slots_dropped = 0
    n_kept = 0
    total_slots = 0

    with texts_jsonl.open("w", encoding="utf-8") as f_txt:
        def add_text(s: str, kind: str = "p") -> int:
            raw_b = f"{kind}\x00{s}".encode("utf-8")
            key = hashlib.sha256(raw_b).hexdigest()
            idx = text_idx_by_hash.get(key)
            if idx is None:
                idx = len(text_idx_by_hash)
                text_idx_by_hash[key] = idx
                f_txt.write(json.dumps([kind, s], ensure_ascii=False) + "\n")
            return idx

        for a in iter_json_array_items(lmm_path):
            n_raw += 1
            uid = a["question_id"]
            ids = a["haystack_session_ids"]
            if uid.endswith("_abs"):
                n_abs += 1
                continue

            had_raw_dup = len(set(ids)) != len(ids)
            if had_raw_dup:
                n_raw_dup_items += 1

            ts = [stamp(s) for s in a["haystack_dates"]]
            order = sorted(range(len(ids)), key=ts.__getitem__)
            ans_set = set(a["answer_session_ids"])

            seen_sid_txt: dict[str, str] = {}
            dedup_ids: list[str] = []
            dedup_ts: list[datetime.datetime] = []
            docs: list[list[str]] = []
            for j in order:
                sid = ids[j]
                sess_lines = [t["role"] + ": " + t["content"] for t in a["haystack_sessions"][j]]
                joined = "\n".join(sess_lines)
                if sid in seen_sid_txt:
                    assert seen_sid_txt[sid] == joined, f"Content mismatch for dup sid {sid} in {uid}"
                    assert sid not in ans_set, f"Answer sid {sid} duplicated in {uid}"
                    n_dup_slots_dropped += 1
                    continue
                seen_sid_txt[sid] = joined
                dedup_ids.append(sid)
                dedup_ts.append(ts[j])
                docs.append(sess_lines)

            target = sorted(set(dedup_ids.index(s) for s in a["answer_session_ids"]))
            assert 0 < len(target) < len(docs), f"Invalid target on {uid}"

            late = sum(t > stamp(a["question_date"]) for t in dedup_ts)
            q_id = add_text(a["question"], "q")
            doc_ids = [add_text("\n".join(doc), "p") for doc in docs]
            doc_word_counts = [sum(len(s.split()) for s in doc) for doc in docs]
            doc_turn_counts = [len(doc) for doc in docs]

            in_lmes_458 = uid in lmes_458_uids
            is_raw_unique_45 = not had_raw_dup

            rows.append({
                "ds": "LMM",
                "group": uid,
                "uid": uid,
                "q": q_id,
                "docs": doc_ids,
                "y": target,
                "count": doc_turn_counts,
                "word_count": doc_word_counts,
                "late": late,
                "in_lmes_458": in_lmes_458,
                "is_raw_unique_45": is_raw_unique_45,
            })
            total_slots += len(docs)
            n_kept += 1

            n_trim = len(dedup_ids) - late
            if max(target) < n_trim:
                rows.append({
                    "ds": "LMT",
                    "group": uid,
                    "uid": uid,
                    "q": q_id,
                    "docs": doc_ids[:n_trim],
                    "y": target,
                    "count": doc_turn_counts[:n_trim],
                    "word_count": doc_word_counts[:n_trim],
                    "late": 0,
                    "in_lmes_458": in_lmes_458,
                    "is_raw_unique_45": is_raw_unique_45,
                })

            if n_raw % 100 == 0:
                print(
                    f"  streamed {n_raw} items -> LMM kept={n_kept}, slots={total_slots}, "
                    f"unique_texts={len(text_idx_by_hash)} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    lmm_rows = [r for r in rows if r["ds"] == "LMM"]
    lmt_rows = [r for r in rows if r["ds"] == "LMT"]
    meta = {
        "n_raw": n_raw,
        "n_abs_excluded": n_abs,
        "n_raw_items_with_dup_distractors": n_raw_dup_items,
        "n_dup_distractor_slots_dropped": n_dup_slots_dropped,
        "n_lmm": len(lmm_rows),
        "n_lmm_matched_458": sum(1 for r in lmm_rows if r["in_lmes_458"]),
        "n_lmm_raw_unique_45": sum(1 for r in lmm_rows if r["is_raw_unique_45"]),
        "n_lmt": len(lmt_rows),
        "total_session_slots_lmm": total_slots,
        "unique_session_passages": len({j for r in lmm_rows for j in r["docs"]}),
        "unique_texts_total": len(text_idx_by_hash),
        "multi_answer_lmm": sum(len(r["y"]) > 1 for r in lmm_rows),
        "total_session_slots_lmt": sum(len(r["docs"]) for r in lmt_rows),
    }
    (CACHE_DIR / "lmm_rows.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False), encoding="utf-8"
    )
    print("DONE prepare:\n", json.dumps(meta, indent=2), flush=True)


def stage_encode() -> None:
    """Runs in `crop_disease` CUDA env: exact unified/encode.py E5-small-v2 encoding."""
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(EXP_DIR))
    from exp4_hetero_agent_audit.embeddings import FrozenMiniLMEncoder

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"E5-small-v2 encoding on {dev}...", flush=True)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    enc = FrozenMiniLMEncoder(E5_MODEL_DIR, E5_HASHES, max_len=512, num_threads=4)
    tok = enc.tok
    tok._wordpiece = functools.lru_cache(maxsize=250000)(tok._wordpiece)

    texts_jsonl = CACHE_DIR / "lmm_unique_texts.jsonl"
    # Read lines sequentially; only retain probe first, stream chunks cleanly
    probe_q = []
    probe_p = []
    n_texts = 0
    with texts_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            n_texts += 1
            k, s = json.loads(line)
            if k == "q" and len(probe_q) < 10:
                probe_q.append(s)
            elif k == "p" and len(probe_p) < 10:
                probe_p.append(s[:220])
    print(f"Total unique texts to encode: {n_texts}", flush=True)

    prefix_q = tok.encode("query: ")[0][:-1]
    prefix_p = tok.encode("passage: ")[0][:-1]
    assert len(prefix_q) == 3 and len(prefix_p) == 3

    def blocks(k: str, s: str):
        prefix = prefix_q if k == "q" else prefix_p
        ids = [x for w in tok._basic_tokenize(s) for x in tok._wordpiece(w)]
        for j in range(0, max(len(ids), 1), 508):
            part = ids[j : j + 508]
            yield np.asarray(prefix + part + [tok.sep_id], dtype=np.int32), max(len(part), 1)

    @torch.inference_mode()
    def run_gpu(batch: list[np.ndarray]) -> np.ndarray:
        pad = np.zeros((len(batch), max(map(len, batch))), np.int64)
        for i, seq in enumerate(batch):
            pad[i, : len(seq)] = seq
        u = torch.tensor(pad, device=dev)
        mask = torch.arange(u.size(1), device=dev)[None, :] < torch.tensor(list(map(len, batch)), device=dev)[:, None]
        bias = (1 - mask.float()[:, None, None, :]) * (-1e4)
        x = enc.w_word[u] + enc.w_pos[: u.size(1)][None, :, :] + enc.w_tt[0]
        def ln(y, w, b):
            return F.layer_norm(y, (enc.hidden,), w, b, enc.eps)
        x = ln(x, enc.emb_ln_w, enc.emb_ln_b)
        for ly in enc.layers:
            def linear(y, name):
                return F.linear(y, ly[name + "_w"], ly[name + "_b"])
            q, k, v = [
                linear(x, name).reshape(len(batch), u.size(1), enc.n_heads, enc.head_dim).transpose(1, 2)
                for name in ("q", "k", "v")
            ]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape_as(x)
            x = ln(x + linear(y, "ao"), ly["aln_w"], ly["aln_b"])
            x = ln(x + linear(F.gelu(linear(x, "i")), "o"), ly["oln_w"], ly["oln_b"])
        return F.normalize((x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True), dim=1).cpu().numpy()

    probe = probe_q + probe_p
    ref, _ = enc.encode([("query: " if i < 10 else "passage: ") + s for i, s in enumerate(probe)])
    for name in ("w_word", "w_pos", "w_tt", "emb_ln_w", "emb_ln_b"):
        setattr(enc, name, getattr(enc, name).to(dev))
    enc.layers = [{k: v.to(dev) for k, v in ly.items()} for ly in enc.layers]
    err = float(np.max(np.abs(run_gpu([next(blocks("q" if i < 10 else "p", s))[0] for i, s in enumerate(probe)]) - ref)))
    print(f"20 CPU reference probes max coordinate diff: {err:.3e}", flush=True)
    assert err < 1e-4, f"Parity check failed: {err}"

    z = np.zeros((n_texts, 384), np.float64)
    total_chunks = 0
    batch_items: list[tuple[int, str, str]] = []

    def process_chunk(chunk_items: list[tuple[int, str, str]]) -> int:
        a = [(i, u, w) for i, k, s in chunk_items for u, w in blocks(k, s)]
        a.sort(key=lambda r: len(r[1]))
        for j in range(0, len(a), 32):
            b = a[j : j + 32]
            vecs = run_gpu([r[1] for r in b])
            for (i, _, w), v in zip(b, vecs):
                z[i] += w * v
        return len(a)

    with texts_jsonl.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            k, s = json.loads(line)
            batch_items.append((idx, k, s))
            if len(batch_items) >= 1000:
                total_chunks += process_chunk(batch_items)
                batch_items.clear()
                if (idx + 1) % 5000 == 0:
                    print(
                        f"  text {idx+1}/{n_texts}, chunks={total_chunks}, sec={time.time()-t0:.1f}",
                        flush=True,
                    )
    if batch_items:
        total_chunks += process_chunk(batch_items)
        batch_items.clear()

    z /= np.linalg.norm(z, axis=1, keepdims=True)
    assert np.isfinite(z).all()
    assert np.allclose(np.linalg.norm(z, axis=1), 1.0)
    np.save(CACHE_DIR / "lmm_e5.npy", z)
    print(
        f"DONE encode: {z.shape}, total_chunks={total_chunks}, sec={time.time()-t0:.1f}, "
        f"peak_vram={torch.cuda.max_memory_allocated() if dev=='cuda' else 0}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["prepare", "encode"])
    args = parser.parse_args()
    if args.stage == "prepare":
        stage_prepare()
    else:
        stage_encode()
