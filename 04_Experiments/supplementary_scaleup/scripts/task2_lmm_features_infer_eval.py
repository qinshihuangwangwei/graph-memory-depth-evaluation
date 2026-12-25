"""Task 2 feature construction, zero-shot LoCoMo checkpoint transfer (NBFNet + GATv2),
and complete R2 session evaluation on LongMemEval-M (LMM & LMT).
Strictly reproduces unified/features.py, unified/train.py, unified/attention.py,
unified/evaluate.py, unified/robust.py, unified/secondary.py, and r2/audit.py::ties.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import sys
import time
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax
from scipy.stats import rankdata

sys.dont_write_bytecode = True

SUP_ROOT = Path(__file__).resolve().parents[1]
UNIFIED_DIR = Path(__file__).resolve().parents[2] / "unified"
DATA_R2_DIR = UNIFIED_DIR / "data"
RES_R2_DIR = UNIFIED_DIR / "results"
CACHE_DIR = SUP_ROOT / "_raw_cache"
OUT_DIR = SUP_ROOT / "results" / "task2_longmemeval_m"

SEEDS = (211, 307, 401)
TOL = 1e-12
TOKEN_RE = re.compile(r"(?u)\b\w+\b")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def standard(x: np.ndarray) -> np.ndarray:
    sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd > 1e-12, sd, 1.0)


def stage_features() -> None:
    """Runs in `exp4` env: builds LMM.npz and LMT.npz matching unified/features.py verbatim."""
    from sklearn.feature_extraction.text import CountVectorizer

    t0 = time.time()
    print("Loading lmm_rows.json, lmm_unique_texts.jsonl, and lmm_e5.npy...", flush=True)
    meta_rows = json.loads((CACHE_DIR / "lmm_rows.json").read_text(encoding="utf-8"))
    rows = meta_rows["rows"]
    vec = np.load(CACHE_DIR / "lmm_e5.npy")

    # Stream word_counts from lmm_unique_texts.jsonl and pre-tokenize docs only once for fast exact BM25
    text_wc: list[int] = []
    # Memory check: storing raw token lists for ~50k unique texts would take ~250 MB; store Counter per text_id OR tokenize only needed docs in integer vocab
    tok_vocab: dict[str, int] = {}
    doc_tok_ids: dict[int, np.ndarray] = {}
    doc_tok_cnt: dict[int, np.ndarray] = {}
    q_tok_counts: dict[int, Counter[int]] = {}
    needed_docs_lmm = {j for r in rows if r["ds"] == "LMM" for j in r["docs"]}
    needed_qs = {r["q"] for r in rows}

    # Keep first 10 LMM rows' raw texts for CountVectorizer exactness assertion
    sample_lmm = [r for r in rows if r["ds"] == "LMM"][:5]
    sample_needed_ids = {j for r in sample_lmm for j in r["docs"]} | {r["q"] for r in sample_lmm}
    sample_raw_texts: dict[int, str] = {}

    n_txt = 0
    with (CACHE_DIR / "lmm_unique_texts.jsonl").open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            n_txt += 1
            _, s = json.loads(line)
            if idx in sample_needed_ids:
                sample_raw_texts[idx] = s
            text_wc.append(len(s.split()))
            if idx in needed_docs_lmm or idx in needed_qs:
                c = Counter(TOKEN_RE.findall(s.lower()))
                if idx in needed_qs:
                    q_tok_counts[idx] = Counter({tok_vocab.setdefault(w, len(tok_vocab)): cnt for w, cnt in c.items()})
                if idx in needed_docs_lmm:
                    w_ids = np.fromiter((tok_vocab.setdefault(w, len(tok_vocab)) for w in c.keys()), dtype=np.int32, count=len(c))
                    w_cnt = np.fromiter(c.values(), dtype=np.float64, count=len(c))
                    doc_tok_ids[idx] = w_ids
                    doc_tok_cnt[idx] = w_cnt

    assert n_txt == len(vec) and np.allclose(np.linalg.norm(vec, axis=1), 1.0)
    pr = np.random.default_rng(20261221).normal(size=(384, 16))

    # Parity test our sparse BM25 vs sklearn CountVectorizer verbatim on first 5 LMM rows
    def space_exact(doc_ids: list[int]):
        n = len(doc_ids)
        assert n > 4
        # Build sparse matrix over local vocab
        local_map: dict[int, int] = {}
        r_idx: list[int] = []
        c_idx: list[int] = []
        v_dat: list[float] = []
        l = np.zeros(n, dtype=np.float64)
        for row_i, did in enumerate(doc_ids):
            wids = doc_tok_ids[did]
            wcnt = doc_tok_cnt[did]
            l[row_i] = float(wcnt.sum())
            for wid, cnt in zip(wids, wcnt):
                col = local_map.get(int(wid))
                if col is None:
                    col = len(local_map)
                    local_map[int(wid)] = col
                r_idx.append(row_i)
                c_idx.append(col)
                v_dat.append(float(cnt))
        X = sparse.csr_matrix((v_dat, (r_idx, c_idx)), shape=(n, len(local_map)), dtype=np.float64)
        df = (X > 0).sum(0).A1
        co = X.tocoo()
        mean_l = l.mean()
        b_data = (co.data * 2.2 / (co.data + 1.2 * (0.25 + 0.75 * l[co.row] / mean_l))) * np.log((n + 1.0) / (df + 0.5))[co.col]
        B = sparse.csr_matrix((b_data, (co.row, co.col)), shape=X.shape).tocsr()

        V = vec[doc_ids]
        S = V @ V.T
        np.fill_diagonal(S, -np.inf)
        knn = np.argsort(-S, axis=1, kind="stable")[:, :4]
        sem = np.zeros((n, n), dtype=np.float64)
        sem[np.arange(n)[:, None], knn] = 1.0
        u = np.eye(n, k=1)
        links = np.maximum(sem, u + u.T)
        return local_map, B, V, knn, sem.sum(0), links / links.sum(1, keepdims=True)

    # Verify parity with CountVectorizer on first 5 rows
    for sr in sample_lmm:
        st = [sample_raw_texts[i] for i in sr["docs"]]
        cv = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
        X_ref = cv.fit_transform(st).tocsr()
        n = len(st)
        df_r = (X_ref > 0).sum(0).A1
        l_r = X_ref.sum(1).A1
        co_r = X_ref.tocoo()
        co_r.data = (co_r.data * 2.2 / (co_r.data + 1.2 * (0.25 + 0.75 * l_r[co_r.row] / l_r.mean()))) * np.log((n + 1) / (df_r + 0.5))[co_r.col]
        bm_ref = (co_r.tocsr() @ cv.transform([sample_raw_texts[sr["q"]]]).T).toarray().ravel()

        lmap, B_fast, *_ = space_exact(sr["docs"])
        q_vec = np.zeros(len(lmap), dtype=np.float64)
        for wid, cnt in q_tok_counts[sr["q"]].items():
            if wid in lmap:
                q_vec[lmap[wid]] = float(cnt)
        bm_fast = B_fast @ q_vec
        assert np.allclose(bm_fast, bm_ref, atol=1e-12, rtol=0), "BM25 parity failed!"
    print("Verified exact CountVectorizer BM25 parity (<1e-12) on 5 LMM histories.", flush=True)

    for ds in ("LMM", "LMT"):
        rs = [r for r in rows if r["ds"] == ds]
        N = max(len(r["docs"]) for r in rs)
        assert N < 32767, f"N={N} exceeds int16 limit!"
        m = len(rs)
        z: dict[str, np.ndarray] = {k: np.zeros((m, N), dtype=np.float64) for k in ("e5", "bm", "w1", "w3", "y")}
        z.update(
            n=np.zeros(m, dtype=int),
            query=np.zeros((m, 16), dtype=np.float64),
            local=np.zeros((m, N, 4), dtype=np.float64),
            knn=np.zeros((m, N, 4), dtype=np.int16),
            uid=np.array([r["uid"] for r in rs]),
            group=np.array([r["group"] for r in rs]),
            late=np.array([r["late"] for r in rs]),
            in_lmes_458=np.array([r["in_lmes_458"] for r in rs], dtype=bool),
            is_raw_unique_45=np.array([r["is_raw_unique_45"] for r in rs], dtype=bool),
        )
        # Keep space cache by tuple(docs) — in LMM, LMM and LMT share prefix docs, within-ds sort by len
        for i, r in enumerate(rs):
            docs = r["docs"]
            n = len(docs)
            lmap, B, V, knn, indeg, P = space_exact(docs)
            q_vec = vec[r["q"]]
            z["n"][i] = n
            z["query"][i] = q_vec @ pr
            z["y"][i, r["y"]] = 1.0
            s = V @ q_vec
            z["e5"][i, :n] = s
            qv = np.zeros(len(lmap), dtype=np.float64)
            for wid, cnt in q_tok_counts[r["q"]].items():
                if wid in lmap:
                    qv[lmap[wid]] = float(cnt)
            z["bm"][i, :n] = B @ qv
            z["knn"][i, :n] = knn
            z["local"][i, :n] = standard(
                np.column_stack([
                    np.log1p([text_wc[k] for k in docs]),
                    np.log1p(r["count"]),
                    np.arange(n, dtype=np.float64),
                    np.log1p(indeg),
                ])
            )
            w = softmax(s / 0.05) @ P
            z["w1"][i, :n] = w
            z["w3"][i, :n] = w @ P @ P
            if (i + 1) % 100 == 0 or (i + 1) == m:
                print(f"  features {ds}: {i+1}/{m} ({time.time()-t0:.1f}s)", flush=True)

        assert np.isfinite(z["bm"]).all() and np.isfinite(z["e5"]).all() and np.isfinite(z["local"]).all()
        np.savez_compressed(CACHE_DIR / f"{ds}.npz", **z)
        print(f"Saved {ds}.npz: m={m}, N={N}, mean_n={z['n'].mean():.2f}, sum_y={z['y'].sum():.0f}", flush=True)


def nbf_inputs_batch(d: dict[str, np.ndarray], sl: slice, torch):
    """Memory-safe batched version of unified/train.py::inputs."""
    n = d["n"][sl]
    e5 = d["e5"][sl]
    q = d["query"][sl]
    knn = d["knn"][sl]
    max_m = int(d["e5"].shape[1])
    B = len(n)
    mask = np.arange(max_m)[None, :] < n[:, None]
    x = np.zeros((B, max_m, 2), np.float32)
    A = np.zeros((B, 3, max_m, max_m), np.float32)
    for i, m in enumerate(n):
        t = e5[i, :m]
        x[i, :m, 0] = (t - t.mean()) / max(float(t.std()), 1e-10)
        x[i, :m, 1] = m * softmax(t / 0.05)
        A[i, 0, knn[i, :m], np.arange(m)[:, None]] = 0.25
        a = np.arange(m - 1)
        A[i, 1, a + 1, a] = 1.0
        A[i, 2, a, a + 1] = 1.0
    return tuple(torch.tensor(v, dtype=torch.float32) for v in (x, q, A, mask))


def stage_infer_nbfnet() -> None:
    """Runs in `exp4` CPU single-thread env: verifies LM.npz replay <1e-6, then infers LMM & LMT."""
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(UNIFIED_DIR))
    from train import SessionNBF

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0 = time.time()

    models = []
    for k in range(5):
        row_m = []
        for s in SEEDS:
            mdl = SessionNBF()
            mdl.load_state_dict(load_file(str(DATA_R2_DIR / f"f{k}_s{s}.safetensors")))
            mdl.eval()
            row_m.append(mdl)
        models.append(row_m)

    @torch.no_grad()
    def run_ds(d: dict[str, np.ndarray], bsz: int = 16) -> np.ndarray:
        m = len(d["n"])
        N = d["e5"].shape[1]
        pred = np.full((3, 5, m, 5, N), np.nan, dtype=np.float64)
        for start in range(0, m, bsz):
            sl = slice(start, min(m, start + bsz))
            xs = nbf_inputs_batch(d, sl, torch)
            mask_d = xs[-1].double()[:, None, :]
            w_cnt = mask_d.sum(2, keepdim=True)
            for k in range(5):
                for h, _ in enumerate(SEEDS):
                    mdl = models[k][h]
                    h_out = mdl(*xs)
                    none_out = mdl(*xs, delete=True)
                    y = torch.cat((h_out, none_out[:, 1:]), dim=1).double()
                    y = (y - (y * mask_d).sum(2, keepdim=True) / w_cnt) * mask_d
                    v = ((y * y).sum(2, keepdim=True) / w_cnt).sqrt().clamp(min=1e-10)
                    pred[h, k, sl] = (y / v).cpu().numpy()
        assert np.isfinite(pred).all()
        return pred

    # Mandatory replay verification on LM.npz
    d_lm = dict(np.load(DATA_R2_DIR / "LM.npz", allow_pickle=False))
    pred_lm = run_ds(d_lm, bsz=32)
    ref_lm = np.load(DATA_R2_DIR / "pred_LM.npz")["scores"]
    replay_err = float(np.max(np.abs(pred_lm - ref_lm)))
    print(f"Mandatory LM.npz NBFNet replay max abs diff: {replay_err:.3e}", flush=True)
    assert replay_err < 1e-6, f"NBFNet replay check failed: {replay_err}"

    for ds in ("LMM", "LMT"):
        d = dict(np.load(CACHE_DIR / f"{ds}.npz", allow_pickle=False))
        pred = run_ds(d, bsz=16)
        np.savez_compressed(CACHE_DIR / f"pred_{ds}.npz", scores=pred)
        print(f"Saved pred_{ds}.npz {pred.shape} ({time.time()-t0:.1f}s)", flush=True)


def stage_infer_gat() -> None:
    """Runs in `crop_disease` CUDA env: verifies GATv2 & GATv2+BM25 on LM.npz, then infers LMM & LMT."""
    import os
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(UNIFIED_DIR))
    from train import SessionNBF
    from attention import GAT

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    t0 = time.time()
    print(f"GAT inference on {dev}...", flush=True)

    @torch.no_grad()
    def run_gat(name: str, hb: bool, d: dict[str, np.ndarray], bsz: int = 4) -> np.ndarray:
        m = len(d["n"])
        N = d["e5"].shape[1]
        mdls = []
        for k in range(5):
            row_m = []
            for s in SEEDS:
                mdl = GAT(hb).to(dev)
                mdl.load_state_dict(load_file(str(DATA_R2_DIR / f"{name}_f{k}_s{s}.safetensors")))
                mdl.eval()
                row_m.append(mdl)
            mdls.append(row_m)

        pred = np.full((3, 5, m, 4, N), np.nan, dtype=np.float64)
        for start in range(0, m, bsz):
            sl = slice(start, min(m, start + bsz))
            x, q, A, mask = nbf_inputs_batch(d, sl, torch)
            if hb:
                bm_slice = d["bm"][sl].copy()
                for i_b, n_b in enumerate(d["n"][sl]):
                    w = bm_slice[i_b, :n_b]
                    w[:] = (w - w.mean()) / max(float(w.std()), 1e-10)
                x = torch.cat([x, torch.tensor(bm_slice, dtype=torch.float32).unsqueeze(-1)], 2)
            A_gat = (A.sum(1) > 0) | torch.eye(A.size(-1), dtype=torch.bool)[None]
            xs = tuple(v.to(dev) for v in (x, q, A_gat, mask))
            mask_d = xs[-1].double()[:, None, :]
            w_cnt = mask_d.sum(2, keepdim=True)
            for k in range(5):
                for h, _ in enumerate(SEEDS):
                    mdl = mdls[k][h]
                    h_out = mdl(*xs)
                    none_out = mdl(*xs, delete=True)
                    y = torch.cat((h_out, none_out[:, 1:]), dim=1).double()
                    y = (y - (y * mask_d).sum(2, keepdim=True) / w_cnt) * mask_d
                    v = ((y * y).sum(2, keepdim=True) / w_cnt).sqrt().clamp(min=1e-10)
                    pred[h, k, sl] = y[:, 1:].div(v[:, 1:]).cpu().numpy()
        assert np.isfinite(pred).all()
        return pred.mean(1)

    d_lm = dict(np.load(DATA_R2_DIR / "LM.npz", allow_pickle=False))
    for hb, name in ((False, "attention"), (True, "hybrid")):
        out_lm = run_gat(name, hb, d_lm, bsz=16)
        err = float(np.max(np.abs(out_lm - np.load(DATA_R2_DIR / f"{name}_LM.npz")["scores"])))
        print(f"Mandatory LM.npz {name} replay max abs diff: {err:.3e}", flush=True)
        assert err < 2e-4, f"{name} replay failed: {err}"

        for ds in ("LMM", "LMT"):
            d = dict(np.load(CACHE_DIR / f"{ds}.npz", allow_pickle=False))
            out = run_gat(name, hb, d, bsz=4)
            np.savez_compressed(CACHE_DIR / f"{name}_{ds}.npz", scores=out)
            print(f"Saved {name}_{ds}.npz {out.shape} ({time.time()-t0:.1f}s)", flush=True)


def stage_evaluate() -> None:
    """Runs in `exp4` (or `base`): exact replication of unified/{evaluate,robust,secondary}.py and r2/audit.py."""
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(UNIFIED_DIR))
    from envelope import SCALE, check as envelope_check, pick, sweep

    # Verify exact envelope algorithm
    envelope_check()

    # Load exact LC transferred thresholds theta from archived designs.csv
    df_lc = pd.read_csv(RES_R2_DIR / "designs.csv")
    lc_thetas = {
        str(r["design"]): F(str(r["theta"]))
        for _, r in df_lc[df_lc["ds"] == "LC"].iterrows()
    }

    def rr(v: np.ndarray, ev: np.ndarray) -> float:
        order = np.argsort(-v)
        hits = np.isin(order, ev)
        j = int(np.argmax(hits))
        i = 0
        while i <= j:
            e = i + int(np.searchsorted(-v[order[i:]], -v[order[i]] + TOL, side="right"))
            if e > j:
                break
            i = e
        n = e - i
        k = int(hits[i:e].sum())
        if n == 1:
            return 1.0 / (i + 1)
        ks = np.arange(1, n - k + 2, dtype=np.float64)
        prob = np.cumprod(np.r_[1.0, 1.0 - k / (n - ks[:-1] + 1.0)]) * k / (n - ks + 1.0)
        return float(prob @ (1.0 / (i + ks)))

    def zrank(v: np.ndarray) -> np.ndarray:
        z = rankdata(v, method="average")
        return (z - z.mean()) / max(float(z.std()), 1e-12)

    def credit(g: np.ndarray) -> np.ndarray:
        return (g > TOL).astype(float) + 0.5 * (np.abs(g) <= TOL)

    DS_EVAL_LIST = ("LMM", "LMM_458", "LMT", "LMM_uniq45")

    def load_sliced_ds(ds: str):
        base_ds = "LMT" if ds == "LMT" else "LMM"
        d = dict(np.load(CACHE_DIR / f"{base_ds}.npz", allow_pickle=False))
        p = np.load(CACHE_DIR / f"pred_{base_ds}.npz")["scores"]
        if ds == "LMM_458":
            mask_r = d["in_lmes_458"]
        elif ds == "LMM_uniq45":
            mask_r = d["is_raw_unique_45"]
        else:
            mask_r = np.ones(len(d["n"]), dtype=bool)
        d = {k: (v[mask_r] if hasattr(v, "shape") and len(v) == len(mask_r) else v) for k, v in d.items()}
        p = p[:, :, mask_r]
        return d, p

    def read_ds(ds: str):
        d, p = load_sliced_ds(ds)
        a = p.mean(axis=(0, 1))
        scores = {k: d[k] for k in ("bm", "e5", "w1", "w3")}
        scores.update({k: a[:, j] for j, k in enumerate(("b0", "one", "three", "empty1", "empty3"))})
        contrasts = {
            "neural": ("one", "three"),
            "delete": ("empty1", "empty3"),
            "walk": ("w1", "w3"),
            "dense3": ("e5", "three"),
            "graph3": ("three", "empty3"),
        }
        for name, t in [(f"seed{s}", x) for s, x in zip(SEEDS, p.mean(1))] + [(f"fold{f}", x) for f, x in enumerate(p.mean(0))]:
            scores[name + "one"] = t[:, 1]
            scores[name + "three"] = t[:, 2]
            contrasts[name] = (name + "one", name + "three")
        return d, scores, contrasts

    def build(ds: str, which: str = "first"):
        d, scores, contrasts = read_ds(ds)
        rows: dict[str, list[dict[str, Any]]] = {k: [] for k in ("W", "L", "B", "N")}
        lists = []
        uall = []
        for i, n in enumerate(d["n"]):
            uid, grp = str(d["uid"][i]), str(d["group"][i])
            sc = {k: v[i, :n] for k, v in scores.items()}
            ev = np.flatnonzero(d["y"][i, :n])
            a = int(ev[0 if which == "first" else -1])
            b = np.flatnonzero(d["y"][i, :n] == 0)
            lists.append(dict(ds=ds, uid=uid, group=grp, count=int(n), positive=len(ev), **{k: rr(v, ev) for k, v in sc.items()}))
            dif = {k: v[a] - v[b] for k, v in sc.items()}
            w = {k: credit(u) for k, u in dif.items()}
            v = {k: w[x] - w[y] for k, (x, y) in contrasts.items()}
            uall.append(dict(ds=ds, uid=uid, group=grp, **{k: float(x.mean()) for k, x in v.items()}))
            loc = d["local"][i, a] - d["local"][i, b]
            active = np.abs(loc).max(1) <= 1.5
            ranks = {k: zrank(sc[k]) for k in ("w1", "w3", "one", "three", "bm")}
            for label, cols in [("W", ["w1", "w3"]), ("L", []), ("B", ["bm"]), ("N", ["one", "three"])]:
                f = np.stack([ranks[k][a] - ranks[k][b] for k in (cols or ["w1", "w3"])], 1)
                ok = active & ((np.abs(f).max(1) <= 0.75) if cols else True)
                if not ok.any():
                    continue
                h = f.mean(1)
                cost = np.sqrt((loc ** 2).sum(1) + ((f ** 2).sum(1) if cols else 0.0))
                matrix = [v[k] for k in contrasts] + [w["one"], w["three"], np.abs(h)]
                rows[label].append(dict(
                    uid=uid, group=grp, a=a, b=b[ok], i=i,
                    h=np.rint(h[ok] * SCALE).astype(np.int64),
                    c=np.rint(cost[ok] * SCALE).astype(np.int64),
                    v=np.stack(matrix, 1)[ok],
                    g1=dif["one"][ok], g3=dif["three"][ok],
                    uniform=float(v["neural"].mean()),
                    full=float(lists[-1]["one"] - lists[-1]["three"]),
                    loc=loc[ok],
                ))
        return lists, uall, rows, list(contrasts)

    def analyze(ds: str, tag: str, rows: list[dict[str, Any]], keys: list[str], transfer: F | None = None, retain: bool = False):
        for r in rows:
            r["v"][:, -1] = np.abs(r["h"])
        rep, m, k, j = sweep(rows)
        n = len(rows)
        out: dict[str, Any] = dict(
            ds=ds, design=tag, n=n, edges=sum(len(r["b"]) for r in rows), single=sum(len(r["b"]) == 1 for r in rows),
            uniform=float(np.mean([r["uniform"] for r in rows])), full=float(np.mean([r["full"] for r in rows])),
            lo=float(sum(r["v"][:, 0].min() for r in rows) / n),
            hi=float(sum(r["v"][:, 0].max() for r in rows) / n),
            pathLo=float(m[:, 2].min() / n),
            pathHi=float(m[:, 2].max() / n),
            states=len(rep), theta=str(rep[j]), tilt=float(rep[j]),
        )
        sel: dict[str, list[int]] = {}
        for mode, t_val in [("D", rep[k]), ("H", rep[j]), ("transfer", transfer if transfer is not None else rep[j])]:
            sel[mode] = idx = [pick(r, t_val) for r in rows]
            x = np.stack([r["v"][a] for r, a in zip(rows, idx)])
            out[mode + "h"] = float(np.mean([r["h"][a] for r, a in zip(rows, idx)]) / SCALE)
            out[mode + "abs"] = float(x[:, -1].mean() / SCALE)
            out[mode + "cost"] = float(np.mean([r["c"][a] for r, a in zip(rows, idx)]) / SCALE)
            out[mode + "bal"] = float(np.abs(np.stack([r["loc"][a] for r, a in zip(rows, idx)]).mean(0)).max())
            for l_idx, key in enumerate(keys + ["yOne", "yThree"]):
                out[mode + "_" + key] = float(x[:, l_idx].mean())
        flips = np.array([a != b for a, b in zip(sel["D"], sel["H"])])
        change = [r["v"][b, 0] - r["v"][a, 0] for r, a, b in zip(rows, sel["D"], sel["H"])]
        out.update(
            changed=int(sum(flips)),
            up=int(sum(y > 0 for y in change)),
            down=int(sum(y < 0 for y in change)),
            shift=float(np.mean(change)),
            reversal=int(out["D_neural"] * out["H_neural"] < 0),
        )
        if retain:
            path = [
                dict(t=str(t_v), theta=float(t_v), state="open" if z_i % 2 == 0 else "tie",
                     h=float(m[z_i, 0] / SCALE / n), cost=float(m[z_i, 1] / SCALE / n),
                     **{name: float(m[z_i, l_i + 2] / n) for l_i, name in enumerate(keys)})
                for z_i, t_v in enumerate(rep)
            ]
            write_csv(OUT_DIR / f"path_{ds}.csv", path)
            pairs = []
            for i_r, r in enumerate(rows):
                for a_pos, b_val in enumerate(r["b"]):
                    pairs.append(dict(
                        uid=r["uid"], group=r["group"], i=r["i"], a=r["a"], b=int(b_val),
                        h=int(r["h"][a_pos]), c=int(r["c"][a_pos]), v=float(r["v"][a_pos, 0]),
                        g1=float(r["g1"][a_pos]), g3=float(r["g3"][a_pos]),
                        D=int(a_pos == sel["D"][i_r]), H=int(a_pos == sel["H"][i_r]), transfer=int(a_pos == sel["transfer"][i_r]),
                    ))
            write_csv(OUT_DIR / f"edges_{ds}.csv", pairs)
        return out

    # 1. evaluate.py replication
    full_all = []; uniform_all = []; results_all = []; desc_all = []
    for which in ("first", "last"):
        for ds in DS_EVAL_LIST:
            lists, u, rows, keys = build(ds, which)
            if which == "first":
                full_all += lists
                uniform_all += u
                desc_all.append(dict(ds=ds, n=len(u), **{k: float(np.mean([r[k] for r in lists])) for k in list(lists[0])[5:]}, U=float(np.mean([r["neural"] for r in u]))))
            common = set.intersection(*[{r["uid"] for r in rs} for rs in rows.values()])
            for key, rs in rows.items():
                if which == "last" and key != "W":
                    continue
                for subset in ([False, True] if which == "first" else [False]):
                    label = key + ("_common" if subset else "") + ("_last" if which == "last" else "")
                    use = [r for r in rs if (not subset) or (r["uid"] in common)]
                    if not use:
                        continue
                    out = analyze(ds, label, use, keys, lc_thetas.get(label), label == "W")
                    results_all.append(out)
                    print(f"  {ds} {label}: n={out['n']}, edges={out['edges']}, D={out['D_neural']:.5f}, H={out['H_neural']:.5f}, rev={out['reversal']}", flush=True)

    write_csv(OUT_DIR / "full.csv", full_all)
    write_csv(OUT_DIR / "uniform.csv", uniform_all)
    write_csv(OUT_DIR / "designs.csv", results_all)
    write_csv(OUT_DIR / "mrr.csv", desc_all)

    # 2. robust.py replication (independent half-line verification + perturbation box bounds)
    robust_rows = []
    discordant_summary = {}
    for ds in DS_EVAL_LIST:
        f = pd.read_csv(OUT_DIR / f"edges_{ds}.csv", float_precision="round_trip")
        p = pd.read_csv(OUT_DIR / f"path_{ds}.csv", float_precision="round_trip")
        t_list = list(map(F, p.t))
        where = {x: i for i, x in enumerate(t_list)}
        a_sp, b_sp, vals_sp = [], [], []
        for _, grp in f.groupby("uid", sort=False):
            hh = grp.h.tolist()
            cc = grp.c.tolist()
            for j, (h_v, c_v) in enumerate(zip(hh, cc)):
                lo = hi = None; ok = True; closed = [True, True]
                for k, (hk, ck) in enumerate(zip(hh, cc)):
                    if k == j:
                        continue
                    if h_v == hk:
                        if (ck, k) < (c_v, j):
                            ok = False; break
                        continue
                    u_v = F(ck - c_v, h_v - hk)
                    if h_v < hk:
                        if lo is None or lo < u_v:
                            lo = u_v; closed[0] = j < k
                        elif lo == u_v:
                            closed[0] &= (j < k)
                    else:
                        if hi is None or hi > u_v:
                            hi = u_v; closed[1] = j < k
                        elif hi == u_v:
                            closed[1] &= (j < k)
                if not ok or (lo is not None and hi is not None and (lo > hi or (lo == hi and not all(closed)))):
                    continue
                i_lo = 0 if lo is None else where[lo] + int(not closed[0])
                i_hi = len(t_list) if hi is None else where[hi] + int(closed[1])
                assert i_lo < i_hi
                a_sp.append(i_lo); b_sp.append(grp.index[j]); vals_sp.append(1)
                if i_hi < len(t_list):
                    a_sp.append(i_hi); b_sp.append(grp.index[j]); vals_sp.append(-1)
        M_sp = sparse.coo_matrix((vals_sp, (a_sp, b_sp)), shape=(len(t_list), len(f))).tocsr()
        n_q = f.uid.nunique()
        def score_path(v_arr):
            return np.cumsum(M_sp @ v_arr, axis=0) / n_q
        assert (score_path(np.ones(len(f))) == 1).all()
        assert np.allclose(score_path(f.v.to_numpy()), p.neural)
        assert np.allclose(score_path(f.h.to_numpy()) / 1e6, p.h)
        assert np.allclose(score_path(f.c.to_numpy()) / 1e6, p.cost)

        g1 = f.g1.to_numpy()
        g3 = f.g3.to_numpy()
        def extremes(r: float):
            v = np.stack((credit(g1 - 2 * r) - credit(g3 + 2 * r), credit(g1 + 2 * r) - credit(g3 - 2 * r)), 1)
            z = score_path(v)
            return {"path": np.array([z[:, 0].min(), z[:, 1].max()]), **{s: f[s].to_numpy() @ v / n_q for s in ("D", "H")}}

        recs = []
        for eps in (0.0, 0.001, 0.01, 0.05, 0.10):
            for s, (lo_v, hi_v) in extremes(eps).items():
                recs.append(dict(ds=ds, budget=eps, scope=s, lo=float(lo_v), hi=float(hi_v)))
        for s in ("path", "D", "H"):
            for k in (0, 1):
                def reached(r: float) -> bool:
                    return ((-1) ** k) * extremes(r)[s][k] <= 0
                lo_r = hi_r = 0.0
                if not reached(0.0):
                    hi_r = float(max(np.max(np.abs(g1)), np.max(np.abs(g3)))) + 1.0
                    for _ in range(45):
                        mid = 0.5 * (lo_r + hi_r)
                        if reached(mid):
                            hi_r = mid
                        else:
                            lo_r = mid
                    assert reached(hi_r) and (not reached(lo_r)) and (hi_r - lo_r < 1e-9)
                for x in recs:
                    if x["scope"] == s:
                        x[["radiusNonpositive", "radiusNonnegative"][k]] = float(hi_r)
        robust_rows.extend(recs)
        discordant_summary[ds] = {
            "n_queries": int(n_q),
            "n_edges": int(len(f)),
            "n_states": int(len(p)),
            "discordant_rows_any_edge": int(f[f.v != 0].uid.nunique()),
            "varying_rows": int(sum(f.groupby("uid").v.nunique() > 1)),
        }
    write_csv(OUT_DIR / "robustness.csv", robust_rows)

    # 3. secondary.py replication (NBFNet, GATv2, GATv2+BM25 MRR & W net credits)
    net_rows = []
    for ds in DS_EVAL_LIST:
        base_ds = "LMT" if ds == "LMT" else "LMM"
        f = pd.read_csv(OUT_DIR / f"edges_{ds}.csv", float_precision="round_trip")
        # Map global edge index `i` from sliced dataset back to sliced numpy array position
        uid_to_pos: dict[str, int] = {}
        d_raw = dict(np.load(CACHE_DIR / f"{base_ds}.npz", allow_pickle=False))
        if ds == "LMM_458":
            mask_r = d_raw["in_lmes_458"]
        elif ds == "LMM_uniq45":
            mask_r = d_raw["is_raw_unique_45"]
        else:
            mask_r = np.ones(len(d_raw["n"]), dtype=bool)
        d = {k: (v[mask_r] if hasattr(v, "shape") and len(v) == len(mask_r) else v) for k, v in d_raw.items()}
        for pos_i, u_s in enumerate(d["uid"]):
            uid_to_pos[str(u_s)] = pos_i
        edge_pos = np.array([uid_to_pos[str(u_s)] for u_s in f["uid"]], dtype=int)
        y_list = [np.flatnonzero(t) for t in d["y"]]
        m_arr = d["n"]
        def norm_scores(V):
            N_out = V.copy()
            for i_row, n_row in enumerate(m_arr):
                N_out[i_row, :n_row] = (V[i_row, :n_row] - V[i_row, :n_row].mean()) / max(float(V[i_row, :n_row].std()), 1e-10)
            return N_out
        skip = (norm_scores(d["e5"]) + norm_scores(d["bm"])) / 2.0
        rr_skip = np.array([rr(row[:n_r], j_r) for row, n_r, j_r in zip(skip, m_arr, y_list)])
        for model in ("pred", "attention", "hybrid"):
            z = np.load(CACHE_DIR / f"{model}_{base_ds}.npz")["scores"]
            if model == "pred":
                z = z[:, :, mask_r].mean(1)[:, :, 1:]
            else:
                z = z[:, mask_r]
            for seed_lbl, a in [("mean", z.mean(0)), *zip(("211", "307", "401"), z)]:
                v_rr = np.stack([np.array([rr(s[:n_r], j_r) for s, n_r, j_r in zip(a[:, k], m_arr, y_list)]) for k in range(4)])
                diff = a[edge_pos, :, f.a.to_numpy()] - a[edge_pos, :, f.b.to_numpy()]
                cr = credit(diff)
                q_c = cr[:, 0] - cr[:, 1]
                entry = dict(
                    ds=ds, model=model, seed=seed_lbl, n=len(m_arr),
                    mrr1=float(v_rr[0].mean()), mrr3=float(v_rr[1].mean()),
                    no1=float(v_rr[2].mean()), no3=float(v_rr[3].mean()),
                    fusion=float(rr_skip.mean()),
                )
                for mode in ("D", "H", "transfer"):
                    sub = f[mode].to_numpy() == 1
                    entry[mode] = float(q_c[sub].mean())
                    entry[mode + "sum"] = float(q_c[sub].sum())
                    entry[mode + "plus"] = int(sum(q_c[sub] > 0))
                    entry[mode + "minus"] = int(sum(q_c[sub] < 0))
                entry["reversal"] = int(entry["D"] * entry["H"] < 0)
                net_rows.append(entry)
    write_csv(OUT_DIR / "networks.csv", net_rows)

    # 4. r2/audit.py::ties replication on LMM, LMM_458, LMT, LMM_uniq45
    tie_rows = []
    for ds in DS_EVAL_LIST:
        a_e = pd.read_csv(OUT_DIR / f"edges_{ds}.csv", float_precision="round_trip")
        z_df = pd.concat([a_e.loc[a_e[k] == 1].assign(rule=k) for k in ("D", "H")])
        a_r, b_r = [z_df[z_df.rule == k].sort_values("uid").reset_index(drop=True) for k in ("D", "H")]
        u_t, v_t = [np.where(np.abs(y[["g1", "g3"]].values) <= TOL, 0, np.sign(y[["g1", "g3"]].values)).astype(int) for y in (a_r, b_r)]
        d_s, h_s = [(x[:, 0] - x[:, 1]) / 2.0 for x in (u_t, v_t)]
        changed = (a_r.b != b_r.b).to_numpy()
        row = dict(
            ds=ds, n=len(a_r), changed=int(changed.sum()),
            D=float(d_s.sum()), H=float(h_s.sum()), shift=float((h_s - d_s).sum()),
            Ddisagree=int(sum(u_t[:, 0] != u_t[:, 1])), Hdisagree=int(sum(v_t[:, 0] != v_t[:, 1])),
        )
        for key, arr in (("D", u_t), ("H", v_t)):
            tab = np.bincount(3 * (arr[:, 0] + 1) + (arr[:, 1] + 1), minlength=9)
            row.update({key + c1 + c2: int(cnt) for (c1, c2), cnt in zip(itertools.product("LTW", repeat=2), tab)})
        tie_rows.append(row)
    write_csv(OUT_DIR / "ties.csv", tie_rows)

    rows_meta = json.loads((CACHE_DIR / "lmm_rows.json").read_text(encoding="utf-8"))["meta"]
    scale_summary = {
        "prepare_meta": rows_meta,
        "discordant_summary": discordant_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "scale_summary.json").write_text(json.dumps(scale_summary, indent=2), encoding="utf-8")

    print("\n=== TASK 2 (LongMemEval-M) SUMMARY ===")
    df_des = pd.DataFrame(results_all)
    print(df_des[df_des["design"] == "W"][["ds", "n", "edges", "D_neural", "H_neural", "pathLo", "pathHi", "lo", "hi", "changed", "reversal"]].to_string(index=False))
    print("\nDiscordant:", discordant_summary)
    print("\nTies:\n", pd.DataFrame(tie_rows).to_string(index=False))
    print("\nNetworks (mean seed):\n", pd.DataFrame([r for r in net_rows if r["seed"] == "mean"])[["ds", "model", "mrr1", "mrr3", "no3", "fusion", "D", "H", "reversal"]].round(4).to_string(index=False))
    print("\nMRR (NBFNet/Baselines):\n", pd.DataFrame(desc_all)[["ds", "n", "bm", "e5", "one", "three", "empty3"]].round(4).to_string(index=False))
    print("\nRobustness eta=0 and 0.01:\n", pd.DataFrame([r for r in robust_rows if r["budget"] in (0.0, 0.01)]).round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["features", "infer_nbfnet", "infer_gat", "evaluate"])
    args = parser.parse_args()
    if args.stage == "features":
        stage_features()
    elif args.stage == "infer_nbfnet":
        stage_infer_nbfnet()
    elif args.stage == "infer_gat":
        stage_infer_gat()
    else:
        stage_evaluate()
