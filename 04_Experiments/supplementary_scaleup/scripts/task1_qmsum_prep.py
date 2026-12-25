"""Task 1 preparation on QMSum: download, parse, spaCy NER, and MiniLM encoding."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True

SUP_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parents[2]
CACHE_DIR = SUP_ROOT / "_raw_cache"
QMSUM_DIR = CACHE_DIR / "qmsum"

QMSUM_URLS = {
    "train": "https://raw.githubusercontent.com/Yale-LILY/QMSum/main/data/ALL/jsonl/train.jsonl",
    "val": "https://raw.githubusercontent.com/Yale-LILY/QMSum/main/data/ALL/jsonl/val.jsonl",
    "test": "https://raw.githubusercontent.com/Yale-LILY/QMSum/main/data/ALL/jsonl/test.jsonl",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest().lower()


def download_qmsum() -> dict[str, str]:
    QMSUM_DIR.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for split, url in QMSUM_URLS.items():
        dst = QMSUM_DIR / f"{split}.jsonl"
        if not dst.exists() or dst.stat().st_size == 0:
            print(f"Downloading QMSum {split} from {url}...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dst.write_bytes(resp.read())
        hashes[split] = sha256_file(dst)
        print(f"  {split}.jsonl: {dst.stat().st_size} bytes, sha256={hashes[split]}", flush=True)
    return hashes


def stage_download_ner() -> None:
    """Runs in `exp4` environment: downloads QMSum, parses turns/queries, runs spaCy NER."""
    t0 = time.time()
    sys.path.insert(0, str(EXP_DIR))
    from exp4_hetero_agent_audit.config import SPACY_MODEL_NAME
    from exp4_hetero_agent_audit.entity_extractor import (
        extract_mentions_from_doc,
        load_spacy_nlp,
    )
    import spacy

    file_hashes = download_qmsum()
    nlp = load_spacy_nlp(SPACY_MODEL_NAME)

    meetings = []
    transcript_hashes: set[str] = set()
    unique_texts: set[str] = set()

    for split in ("train", "val", "test"):
        lines = (QMSUM_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        for local_idx, line in enumerate(lines):
            obj = json.loads(line)
            sid = f"qmsum_{split}_{local_idx:03d}"
            raw_turns = obj["meeting_transcripts"]
            th = hashlib.sha256(json.dumps(raw_turns, sort_keys=True).encode("utf-8")).hexdigest()
            assert th not in transcript_hashes, f"Duplicate transcript detected: {sid}"
            transcript_hashes.add(th)

            utt_texts: list[str] = []
            utt_word_counts: list[int] = []
            for t in raw_turns:
                spk = str(t.get("speaker", "")).strip()
                content = str(t.get("content", "")).strip()
                txt = f"{spk}: {content}" if spk else content
                utt_texts.append(txt)
                utt_word_counts.append(len(content.split()))
                unique_texts.add(txt)

            n_utt = len(utt_texts)
            queries = []
            for q_idx, q in enumerate(obj.get("specific_query_list", [])):
                q_txt = str(q["query"]).strip()
                ev_set: set[int] = set()
                for sp in q.get("relevant_text_span", []):
                    a, b = int(sp[0]), int(sp[1])
                    for k in range(max(0, a), min(n_utt - 1, b) + 1):
                        ev_set.add(k)
                ev = sorted(ev_set)
                if 0 < len(ev) < n_utt:
                    qa_uid = f"{sid}__q{q_idx:03d}"
                    queries.append({"qa_uid": qa_uid, "qa_index": q_idx, "question": q_txt, "ev": ev})
                    unique_texts.add(q_txt)

            if not queries:
                continue

            utt_mentions = [
                extract_mentions_from_doc(doc)
                for doc in nlp.pipe(utt_texts, batch_size=256)
            ]
            q_mentions_list = [
                extract_mentions_from_doc(doc)
                for doc in nlp.pipe([q["question"] for q in queries], batch_size=128)
            ]
            q_mentions = {q["qa_uid"]: q_mentions_list[i] for i, q in enumerate(queries)}

            for ms in utt_mentions:
                unique_texts.update(ms)
            for ms in q_mentions_list:
                unique_texts.update(ms)

            meetings.append({
                "conv_idx": len(meetings),
                "sample_id": sid,
                "split": split,
                "n_utt": n_utt,
                "utt_texts": utt_texts,
                "utt_word_counts": utt_word_counts,
                "queries": queries,
                "utterance_mentions": utt_mentions,
                "question_mentions": q_mentions,
            })
            if len(meetings) % 40 == 0 or len(meetings) == 232:
                print(f"  NER parsed {len(meetings)} meetings ({time.time()-t0:.1f}s)", flush=True)

    assert len(meetings) == 232, f"Expected 232 meetings, got {len(meetings)}"
    total_q = sum(len(m["queries"]) for m in meetings)
    total_turns = sum(m["n_utt"] for m in meetings)
    assert total_q == 1576, f"Expected 1576 valid specific queries, got {total_q}"

    parsed_payload = {
        "meta": {
            "dataset": "QMSum",
            "split_sha256": file_hashes,
            "spacy_model": SPACY_MODEL_NAME,
            "spacy_version": spacy.__version__,
            "model_version": nlp.meta.get("version", "unknown"),
            "n_meetings": len(meetings),
            "n_turns": total_turns,
            "n_queries": total_q,
        },
        "meetings": meetings,
    }
    parsed_path = CACHE_DIR / "qmsum_parsed_ner.json"
    parsed_path.write_text(json.dumps(parsed_payload, ensure_ascii=False), encoding="utf-8")

    sorted_texts = sorted(unique_texts)
    uniq_path = CACHE_DIR / "qmsum_unique_texts.json"
    uniq_path.write_text(json.dumps(sorted_texts, ensure_ascii=False), encoding="utf-8")

    print(
        f"DONE download_ner: G={len(meetings)}, turns={total_turns}, queries={total_q}, "
        f"unique_texts={len(sorted_texts)}, elapsed={time.time()-t0:.1f}s",
        flush=True,
    )


def stage_encode_minilm() -> None:
    """Runs in `crop_disease` CUDA environment: encodes all unique QMSum strings with frozen MiniLM."""
    import functools
    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(EXP_DIR))
    from exp4_hetero_agent_audit.config import EXPECTED_MINILM_SHA256, MINILM_CACHE_DIR, MINILM_MAX_LEN
    from exp4_hetero_agent_audit.embeddings import FrozenMiniLMEncoder

    t0 = time.time()
    texts = json.loads((CACHE_DIR / "qmsum_unique_texts.json").read_text(encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"MiniLM encoding {len(texts)} unique QMSum texts on {dev}...", flush=True)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    enc = FrozenMiniLMEncoder(
        cache_dir=MINILM_CACHE_DIR,
        expected_hashes=EXPECTED_MINILM_SHA256,
        max_len=MINILM_MAX_LEN,
        num_threads=4,
    )
    tok = enc.tok
    tok._wordpiece = functools.lru_cache(maxsize=200000)(tok._wordpiece)

    # 20 CPU reference probes
    probe = [t for t in texts if len(t) > 10][:10] + [t for t in texts if len(t) > 80][:10]
    ref_emb, _ = enc.encode(probe, batch_size=20)

    # Move encoder tensors to GPU (FP32)
    for name in ("w_word", "w_pos", "w_tt", "emb_ln_w", "emb_ln_b"):
        setattr(enc, name, getattr(enc, name).to(dev))
    enc.layers = [{k: v.to(dev) for k, v in ly.items()} for ly in enc.layers]

    @torch.inference_mode()
    def encode_gpu_batch(id_seqs: list[list[int]]) -> np.ndarray:
        bsz = len(id_seqs)
        max_l = max(len(s) for s in id_seqs)
        pad = np.full((bsz, max_l), tok.pad_id, dtype=np.int64)
        lens = np.empty(bsz, dtype=np.int64)
        for bi, seq in enumerate(id_seqs):
            pad[bi, : len(seq)] = seq
            lens[bi] = len(seq)
        u = torch.tensor(pad, device=dev, dtype=torch.long)
        mask = (torch.arange(max_l, device=dev)[None, :] < torch.tensor(lens, device=dev)[:, None]).float()
        x = (
            enc.w_word[u]
            + enc.w_pos[:max_l][None, :, :]
            + enc.w_tt[0]
        )
        x = F.layer_norm(x, (enc.hidden,), enc.emb_ln_w, enc.emb_ln_b, enc.eps)
        attn_bias = (1.0 - mask[:, None, None, :]) * (-1e4)
        for ly in enc.layers:
            q = F.linear(x, ly["q_w"], ly["q_b"]).view(bsz, max_l, enc.n_heads, enc.head_dim).transpose(1, 2)
            k = F.linear(x, ly["k_w"], ly["k_b"]).view(bsz, max_l, enc.n_heads, enc.head_dim).transpose(1, 2)
            v = F.linear(x, ly["v_w"], ly["v_b"]).view(bsz, max_l, enc.n_heads, enc.head_dim).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias).transpose(1, 2).reshape(bsz, max_l, enc.hidden)
            x = F.layer_norm(x + F.linear(ctx, ly["ao_w"], ly["ao_b"]), (enc.hidden,), ly["aln_w"], ly["aln_b"], enc.eps)
            x = F.layer_norm(x + F.linear(F.gelu(F.linear(x, ly["i_w"], ly["i_b"])), ly["o_w"], ly["o_b"]), (enc.hidden,), ly["oln_w"], ly["oln_b"], enc.eps)
        m_exp = mask.unsqueeze(-1)
        pooled = (x * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1e-9)
        return F.normalize(pooled, p=2, dim=1).cpu().numpy()

    probe_ids = [tok.encode(t, max_len=enc.max_len)[0] for t in probe]
    gpu_probe = encode_gpu_batch(probe_ids)
    max_err = float(np.max(np.abs(gpu_probe - ref_emb)))
    print(f"  20 CPU vs {dev} probe max abs diff: {max_err:.3e}", flush=True)
    assert max_err < 1e-4, f"Parity check failed: {max_err}"

    tokenized = []
    n_trunc = 0
    for idx, t in enumerate(texts):
        ids, trunc = tok.encode(t, max_len=enc.max_len)
        n_trunc += int(trunc)
        tokenized.append((len(ids), idx, ids))
    tokenized.sort(key=lambda r: r[0])

    out = np.empty((len(texts), enc.hidden), dtype=np.float32)
    bsz = 256
    for start in range(0, len(tokenized), bsz):
        batch = tokenized[start : start + bsz]
        vecs = encode_gpu_batch([r[2] for r in batch])
        for (_, orig_idx, _), v in zip(batch, vecs):
            out[orig_idx] = v
        if (start // bsz) % 100 == 0:
            print(f"  encoded {min(start + bsz, len(tokenized))}/{len(tokenized)} ({time.time()-t0:.1f}s)", flush=True)

    norms = np.linalg.norm(out.astype(np.float64), axis=1)
    assert np.isfinite(out).all()
    assert np.allclose(norms, 1.0, atol=1e-5)

    meta = {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "max_len": enc.max_len,
        "dim": int(out.shape[1]),
        "n_texts": len(texts),
        "n_truncated": n_trunc,
        "probe_max_err": max_err,
        "weight_hashes": {k: v["sha256"] for k, v in enc.weight_report.items()},
    }
    npy_path = CACHE_DIR / "qmsum_minilm_embeddings.npy"
    np.save(npy_path, out)
    (CACHE_DIR / "qmsum_minilm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE encode_minilm: {out.shape}, trunc={n_trunc}/{len(texts)}, elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["download_ner", "encode_minilm"])
    args = parser.parse_args()
    if args.stage == "download_ner":
        stage_download_ner()
    else:
        stage_encode_minilm()
