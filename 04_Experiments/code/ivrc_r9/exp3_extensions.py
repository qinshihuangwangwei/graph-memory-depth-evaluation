"""Experiment 3 Extension Module (r10.1):
  1. Frozen 384-D pretrained neural embeddings (`all-MiniLM-L6-v2`, zero in-corpus
     fine-tuning, 0.0% OOV) evaluated on the EXACT same 12 NLTK Gutenberg narratives
     and 981 probes (Regimes A, B, C) as `exp3_realtext_audit.py`.
  2. Post-hoc three-step matching audit case study on all 10 official multi-session
     LoCoMo conversations (`locomo10.json`, Maharana et al., ACL 2024), enforcing
     strictly pre-probe vocabularies, cross-session recurrence probes, 5-obs. and
     strict WP* calipers, leave-one-conversation-out Topo-Log, 3-draw degree-preserving
     rewiring, and BOTH out-of-conversation 32-D TF-IDF/SVD and frozen 384-D MiniLM
     semantic channels.

Strictly deterministic seeds, zero future-token leakage, zero modification of frozen assets.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
from scipy.stats import binomtest, rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ivrc_r9.exp3_realtext_audit import (
    CORPUS_FILES,
    STOPWORDS,
    _book_cluster_ci_vals,
    _extract_prefix_vocab_stream,
    _rewire_degree_weight_preserving,
    _smd,
    _tokenize_content,
)
from ivrc_r9.minilm_encoder import (
    DEFAULT_CACHE_DIR,
    encode_texts_minilm,
    load_cached_embeddings,
    minilm_file_hashes,
    save_cached_embeddings,
)
from ivrc_r9.operators import (
    bfs_distances_from_trace,
    build_cooccurrence_matrix,
    build_trace_vector,
    eligible_mask,
    score_mechanism_p,
    score_ppr,
    score_recv_norm_p,
    score_recv_norm_tau,
    walk_profile,
)

LOCOMO_EXTRA_STOP = {
    "yeah", "really", "actually", "something", "anything", "things", "thing",
    "sure", "great", "sounds", "pretty", "going", "doing", "getting", "dont",
    "cant", "didnt", "thats", "youre", "theyre", "been", "being", "having",
    "maybe", "totally", "definitely", "awesome", "nice", "hope", "glad",
    "thanks", "thank", "wow", "haha", "ohhh", "okay", "right", "today",
    "yesterday", "tomorrow", "week", "month", "days", "time", "recently",
}
LOCOMO_STOPWORDS = STOPWORDS | LOCOMO_EXTRA_STOP


def _zscore_on_elig(arr: np.ndarray, elig: np.ndarray) -> np.ndarray:
    vals = arr[elig]
    sd = float(np.std(vals))
    return np.zeros_like(arr) if sd <= 1e-12 else (arr - float(np.mean(vals))) / sd


def _win(sc: np.ndarray, i1: int, i2: int) -> float:
    return 1.0 if sc[i1] > sc[i2] + 1e-12 else (0.5 if abs(sc[i1] - sc[i2]) <= 1e-12 else 0.0)


def _eval_topo_logistic_lodo(recs: list[dict], neg_field: str) -> dict:
    Xp = np.array([r["feat_target"] for r in recs])
    Xn = np.array([r[neg_field] for r in recs])
    Xr = np.array([r["feat_rand"] for r in recs])
    docs = np.array([r["doc"] for r in recs])
    ud = sorted(set(docs))
    dlist, vlist = [], []
    for hd in ud:
        tr, te = docs != hd, docs == hd
        if tr.sum() < 5 or te.sum() == 0:
            continue
        X_tr = np.vstack([Xp[tr], Xr[tr]])
        y_tr = np.concatenate([np.ones(tr.sum()), np.zeros(tr.sum())])
        sc = StandardScaler().fit(X_tr)
        clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(X_tr), y_tr)
        p_pos = clf.predict_proba(sc.transform(Xp[te]))[:, 1]
        p_neg = clf.predict_proba(sc.transform(Xn[te]))[:, 1]
        dlist.extend([hd] * int(te.sum()))
        wins_arr = np.where(
            p_pos > p_neg + 1e-12, 1.0,
            np.where(np.abs(p_pos - p_neg) <= 1e-12, 0.5, 0.0),
        )
        vlist.extend(wins_arr.tolist())
    return _book_cluster_ci_vals(dlist, vlist)


def _summarize_with_binom(recs: list[dict], field: str, keys: list[str]) -> dict:
    docs = [r["doc"] for r in recs]
    n = len(recs)
    out = {}
    for k in keys:
        vals = [r[field][k] for r in recs]
        ci = _book_cluster_ci_vals(docs, vals)
        n_ties = int(sum(1 for v in vals if abs(v - 0.5) < 1e-9))
        k_win = int(round(sum(v for v in vals if v > 0.75)))
        if n > 0 and n_ties == 0:
            p2 = float(binomtest(k_win, n, 0.5, alternative="two-sided").pvalue)
            pgt = float(binomtest(k_win, n, 0.5, alternative="greater").pvalue)
        else:
            p2, pgt = 1.0, 1.0
        out[k] = {
            "win_rate": ci["win_rate"],
            "ci95": ci["ci95"],
            "k": k_win,
            "n": n,
            "n_ties": n_ties,
            "p_binom_two_sided": p2,
            "p_binom_greater": pgt,
        }
    return out


def _embed_matrix_for_vocab(vocab: list[str], emb_lookup: dict[str, np.ndarray]) -> np.ndarray:
    dim = len(next(iter(emb_lookup.values())))
    mat = np.zeros((len(vocab), dim), dtype=np.float64)
    for i, w in enumerate(vocab):
        v = emb_lookup.get(w)
        if v is not None:
            mat[i] = v
    return mat


def _score_sem_centroid(E: np.ndarray, nodes: list[int], o: np.ndarray) -> np.ndarray:
    q = np.zeros(E.shape[1], dtype=np.float64)
    for i_n, tok in enumerate(nodes):
        if o[i_n] > 0:
            q += o[i_n] * E[tok]
    qn = float(np.linalg.norm(q))
    if qn > 1e-12:
        q /= qn
    return np.array([float(E[tok] @ q) for tok in nodes], dtype=np.float64)


# ==============================================================================
# PART 1: Gutenberg-12 with Frozen 384-D all-MiniLM-L6-v2 Embeddings
# ==============================================================================

def _run_gutenberg_minilm_regime(
    all_book_tokens: dict[str, list[str]],
    emb_lookup: dict[str, np.ndarray],
    *,
    regime: str,
    min_gap_frac: float | None,
    min_gap_abs: int,
    window: int,
    h_trace: int,
    h_ref: int,
    vocab_prefix_len: int,
    max_stream_len: int,
    vocab_size: int,
    n_swaps_factor: int,
    seed_base: int,
    caliper_inf: float = 0.45,
    wp_wt_caliper: float = 0.25,
    wp_rank_caliper: float = 0.50,
) -> dict:
    GAMMA, BETA, L_DEPTH, LAM, ALPHA = 0.9, 0.8, 3, 0.85, 0.85
    records = []
    densities, swap_rates, edge_retentions = [], [], []

    for book_idx, fid in enumerate(CORPUS_FILES):
        toks = all_book_tokens[fid]
        items, vocab, raw_pos, cut_vocab = _extract_prefix_vocab_stream(
            toks, vocab_prefix_len=vocab_prefix_len, max_stream_len=max_stream_len,
            vocab_size=vocab_size,
        )
        T = len(items)
        if T < 600:
            continue
        E_neu = _embed_matrix_for_vocab(vocab, emb_lookup)
        assert np.all(np.linalg.norm(E_neu, axis=1) > 0.99), "Unexpected OOV in MiniLM lookup!"

        gap_cut = int(min_gap_frac * T) if min_gap_frac is not None else min_gap_abs
        rng = np.random.default_rng(seed_base + book_idx)

        cand_probes = []
        last_seen: dict[int, int] = {}
        for t in range(T):
            tok = int(items[t])
            if t >= int(0.70 * T) and int(raw_pos[t]) >= cut_vocab and tok in last_seen and (t - last_seen[tok]) >= gap_cut:
                cand_probes.append((t, tok))
            last_seen[tok] = t
        if not cand_probes:
            continue
        probes = cand_probes[::max(1, len(cand_probes) // 30)][:30]
        assert all(int(raw_pos[t]) >= cut_vocab for t, _ in probes)

        for t, target_tok in probes:
            nodes, idx, W = build_cooccurrence_matrix(items, t, window, GAMMA)
            if target_tok not in idx:
                continue
            o, last = build_trace_vector(items, t, nodes, idx, h_trace, BETA)
            elig = eligible_mask(nodes, last, t, h_trace, h_ref)
            ia = idx[target_tok]
            if not elig[ia] or int(elig.sum()) < 20:
                continue
            n_nodes = len(nodes)
            densities.append(float(np.count_nonzero(W > 0) / max(1, n_nodes * (n_nodes - 1))))

            s_neu = _score_sem_centroid(E_neu, nodes, o)
            s_graph_p = score_mechanism_p(W, o, L=L_DEPTH, lam=LAM)
            s_ppr = score_ppr(W, o, alpha=ALPHA)
            s_recv = score_recv_norm_p(W, o, L=L_DEPTH, lam=LAM)
            s_recv_tau = score_recv_norm_tau(W, o, L=L_DEPTH, lam=LAM, tau_mult=1.0)

            s_rew_acc = np.zeros_like(s_graph_p)
            for _ in range(3):
                W_rew, acc_r, ret_r = _rewire_degree_weight_preserving(W, rng, n_swaps_factor=n_swaps_factor)
                swap_rates.append(acc_r)
                edge_retentions.append(ret_r)
                s_rew_acc += score_mechanism_p(W_rew, o, L=L_DEPTH, lam=LAM)
            s_graph_rew = s_rew_acc / 3.0

            z_neu = _zscore_on_elig(s_neu, elig)
            z_gp = _zscore_on_elig(s_graph_p, elig)
            z_rew = _zscore_on_elig(s_graph_rew, elig)
            s_hyb = 0.5 * z_neu + 0.5 * z_gp
            s_hyb_rew = 0.5 * z_neu + 0.5 * z_rew

            bfs = bfs_distances_from_trace(W, o)
            wp = walk_profile(W, o, L=L_DEPTH)
            cnts = np.bincount(items[:t], minlength=len(vocab) + 1)
            feats = np.column_stack([
                np.log1p([float(cnts[tok]) for tok in nodes]),
                np.log1p([float(t - last[tok]) for tok in nodes]),
                np.log1p([float(np.count_nonzero(W[i] > 0)) for i in range(n_nodes)]),
                np.log1p(W.sum(axis=1)),
                np.where(bfs >= 0, bfs.astype(float), 10.0),
            ])
            eidx = np.flatnonzero(elig)
            nidx = eidx[eidx != ia]
            if len(nidx) < 10:
                continue
            fz = (feats - feats[eidx].mean(0)) / np.where(feats[eidx].std(0) > 1e-9, feats[eidx].std(0), 1.0)
            rand_neg = int(rng.choice(nidx))

            coord_diff = np.max(np.abs(fz[nidx] - fz[ia]), axis=1)
            l2_5 = np.linalg.norm(fz[nidx] - fz[ia], axis=1)
            caliper_mask = (coord_diff <= caliper_inf) & (bfs[nidx] == bfs[ia])
            caliper_ok = bool(np.any(caliper_mask))
            wp_ok = False
            if caliper_ok:
                valid_pos = np.flatnonzero(caliper_mask)
                best_i = int(valid_pos[int(np.argmin(l2_5[valid_pos]))])
                matched_neg = int(nidx[best_i])
                wp_r = np.zeros_like(wp)
                for col_j in range(wp.shape[1]):
                    wp_r[eidx, col_j] = rankdata(wp[eidx, col_j]) / (len(eidx) + 1.0)
                wp_z = (wp_r - wp_r[eidx].mean(0)) / np.where(wp_r[eidx].std(0) > 1e-12, wp_r[eidx].std(0), 1.0)
                wp_coord = np.max(np.abs(wp_z[nidx[valid_pos]] - wp_z[ia]), axis=1)
                wt_diff = np.abs(fz[nidx[valid_pos], 3] - fz[ia, 3])
                dist_diff = np.abs(fz[nidx[valid_pos], 1] - fz[ia, 1])
                strict_mask = (wp_coord <= wp_rank_caliper) & (wt_diff <= wp_wt_caliper) & (dist_diff <= 0.35)
                if np.any(strict_mask):
                    wp_ok = True
                    sub = valid_pos[strict_mask]
                    l2_wp = np.linalg.norm(wp_z[nidx[sub]] - wp_z[ia], axis=1)
                    l2_joint = np.sqrt(l2_5[sub] ** 2 + l2_wp ** 2)
                    wp_neg = int(nidx[int(sub[int(np.argmin(l2_joint))])])
                else:
                    wp_neg = matched_neg
            else:
                matched_neg = int(nidx[int(np.argmin(l2_5))])
                wp_neg = matched_neg

            scorers = {
                "sem_minilm": s_neu, "graph_p": s_graph_p, "graph_ppr": s_ppr,
                "graph_recv": s_recv, "graph_recv_tau": s_recv_tau,
                "graph_rewired": s_graph_rew,
                "hybrid_minilm": s_hyb, "hybrid_minilm_rewired": s_hyb_rew,
            }
            records.append({
                "doc": fid,
                "caliper_ok": caliper_ok,
                "wp_ok": wp_ok,
                "sem_gap_5obs": float(abs(z_neu[ia] - z_neu[matched_neg])),
                "sem_gap_wp": float(abs(z_neu[ia] - z_neu[wp_neg])),
                "feat_target": feats[ia].tolist(),
                "feat_rand": feats[rand_neg].tolist(),
                "feat_matched": feats[matched_neg].tolist(),
                "feat_wp": feats[wp_neg].tolist(),
                "wins_unmatched": {k: _win(sc, ia, rand_neg) for k, sc in scorers.items()},
                "wins_5obs": {k: _win(sc, ia, matched_neg) for k, sc in scorers.items()},
                "wins_wp": {k: _win(sc, ia, wp_neg) for k, sc in scorers.items()},
            })

    cal_recs = [r for r in records if r["caliper_ok"]]
    wp_recs = [r for r in records if r["wp_ok"]]
    disc_cal = [r for r in cal_recs if r["sem_gap_5obs"] <= 0.25]
    disc_wp = [r for r in wp_recs if r["sem_gap_wp"] <= 0.25]

    fnames = ("log_freq", "log_dist", "log_deg", "log_weight", "bfs_dist")
    def _max_smd(recs: list[dict], nf: str) -> float:
        Xp = np.array([r["feat_target"] for r in recs])
        Xn = np.array([r[nf] for r in recs])
        return float(max(_smd(Xp[:, i], Xn[:, i]) for i in range(5)))

    mkeys = list(records[0]["wins_unmatched"].keys())
    return {
        "regime": regime,
        "n_books": len(set(r["doc"] for r in records)),
        "n_probes_total": len(records),
        "n_probes_caliper": len(cal_recs),
        "caliper_retention": len(cal_recs) / max(1, len(records)),
        "n_probes_wp_strict": len(wp_recs),
        "wp_strict_retention": len(wp_recs) / max(1, len(records)),
        "n_sem_disconnect_5obs": len(disc_cal),
        "n_sem_disconnect_wp": len(disc_wp),
        "mean_oov_rate": 0.0,
        "max_smd": {
            "unmatched": _max_smd(records, "feat_rand"),
            "matched_5obs": _max_smd(cal_recs, "feat_matched"),
            "matched_wp_strict": _max_smd(wp_recs, "feat_wp"),
        },
        "unmatched_all": _summarize_with_binom(records, "wins_unmatched", mkeys),
        "matched_5obs_caliper": _summarize_with_binom(cal_recs, "wins_5obs", mkeys),
        "matched_wp_strict": _summarize_with_binom(wp_recs, "wins_wp", mkeys),
        "semantic_disconnect_5obs": _summarize_with_binom(disc_cal, "wins_5obs", mkeys) if disc_cal else {},
        "semantic_disconnect_wp": _summarize_with_binom(disc_wp, "wins_wp", mkeys) if disc_wp else {},
    }


# ==============================================================================
# PART 2: LoCoMo-10 Official Multi-Session Conversational Memory Graph Audit
# ==============================================================================

def load_locomo_conversations(locomo_json: Path) -> tuple[list[dict], str]:
    raw = locomo_json.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    data = json.loads(raw.decode("utf-8"))
    convs = []
    for item in data:
        conv = item["conversation"]
        skeys = sorted(
            [k for k in conv if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda s: int(s.split("_")[1]),
        )
        speakers = {
            str(conv.get("speaker_a", "")).lower().strip(),
            str(conv.get("speaker_b", "")).lower().strip(),
        }
        toks: list[str] = []
        sess_ids: list[int] = []
        for si, sk in enumerate(skeys):
            for turn in conv[sk]:
                txt = str(turn.get("text", ""))
                ws = [
                    w.lower()
                    for w in re.findall(r"[A-Za-z]{4,}", txt)
                    if w.lower() not in LOCOMO_STOPWORDS and w.lower() not in speakers
                ]
                toks.extend(ws)
                sess_ids.extend([si] * len(ws))
        convs.append({
            "sample_id": str(item["sample_id"]),
            "n_sessions": len(skeys),
            "tokens": toks,
            "session_ids": sess_ids,
        })
    return convs, sha


def _extract_locomo_prefix_stream(
    tokens: list[str],
    session_ids: list[int],
    *,
    vocab_size: int = 260,
    min_count: int = 2,
    skip_top: int = 5,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, int]:
    """Select vocabulary strictly from the first 50% of conversation tokens
    (zero future-token leakage) and retain corresponding session indices."""
    cut_vocab = int(0.50 * len(tokens))
    counts = Counter(tokens[:cut_vocab])
    ranked = [w for w, c in counts.most_common() if c >= min_count]
    selected = set(ranked[skip_top : skip_top + vocab_size])
    kept = [(i, w, session_ids[i]) for i, w in enumerate(tokens) if w in selected]
    raw_pos = np.array([i for i, _, _ in kept], dtype=np.int64)
    stream_words = [w for _, w, _ in kept]
    kept_sess = np.array([s for _, _, s in kept], dtype=np.int64)
    vocab = sorted(set(stream_words))
    w2id = {w: i for i, w in enumerate(vocab)}
    items = np.array([w2id[w] for w in stream_words], dtype=np.int64)
    return items, vocab, raw_pos, kept_sess, cut_vocab


def _build_locomo_ooc_tfidf(
    convs: list[dict], held_out_id: str, vocab: list[str], dim: int = 32, ctx_win: int = 8
) -> np.ndarray:
    """Strictly out-of-conversation 32-D TF-IDF+SVD trained on the OTHER 9 conversations."""
    per_word: dict[str, list[str]] = {w: [] for w in vocab}
    vset = set(vocab)
    for c in convs:
        if c["sample_id"] == held_out_id:
            continue
        seq = c["tokens"]
        n_s = len(seq)
        for i, w in enumerate(seq):
            if w in vset:
                lo = max(0, i - ctx_win)
                hi = min(n_s, i + ctx_win + 1)
                per_word[w].extend(seq[j] for j in range(lo, hi) if j != i)
    corpus = [" ".join(per_word[w]) for w in vocab]
    vec = TfidfVectorizer(min_df=2, max_features=3000)
    X = vec.fit_transform(corpus)
    k_dim = min(dim, X.shape[0] - 1, X.shape[1] - 1)
    if k_dim < 2:
        return np.zeros((len(vocab), 2), dtype=np.float64)
    svd = TruncatedSVD(n_components=k_dim, random_state=42)
    E = svd.fit_transform(X)
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    return np.divide(E, norms, out=np.zeros_like(E), where=norms > 1e-12)


def run_locomo_audit(
    locomo_json: Path,
    emb_lookup: dict[str, np.ndarray],
    *,
    window: int = 4,
    h_trace: int = 15,
    h_ref: int = 15,
    min_gap_abs: int = 15,
    min_session_gap: int = 1,
    max_probes_per_conv: int = 35,
    caliper_inf: float = 0.45,
    wp_wt_caliper: float = 0.25,
    wp_rank_caliper: float = 0.50,
    n_swaps_factor: int = 8,
    seed_base: int = 61000,
) -> dict:
    """Run the full three-step matching audit across all 10 official LoCoMo conversations."""
    GAMMA, BETA, L_DEPTH, LAM, ALPHA = 0.9, 0.8, 3, 0.85, 0.85
    convs, sha = load_locomo_conversations(locomo_json)

    records = []
    densities, swap_rates, edge_retentions, oov_tfidf = [], [], [], []
    bfs_counts: Counter[int] = Counter()

    for c_idx, c in enumerate(convs):
        sid = c["sample_id"]
        items, vocab, raw_pos, kept_sess, cut_vocab = _extract_locomo_prefix_stream(
            c["tokens"], c["session_ids"], vocab_size=260, min_count=2, skip_top=5,
        )
        T = len(items)
        if T < 400:
            continue
        E_tfidf = _build_locomo_ooc_tfidf(convs, sid, vocab, dim=32)
        E_neu = _embed_matrix_for_vocab(vocab, emb_lookup)
        assert np.all(np.linalg.norm(E_neu, axis=1) > 0.99), "Unexpected OOV in LoCoMo MiniLM lookup!"
        oov_tfidf.append(float(np.mean(np.linalg.norm(E_tfidf, axis=1) <= 1e-12)))

        rng = np.random.default_rng(seed_base + c_idx)
        cand_probes = []
        last_seen: dict[int, int] = {}
        last_sess: dict[int, int] = {}
        for t in range(T):
            tok = int(items[t])
            cur_s = int(kept_sess[t])
            if (
                t >= int(0.55 * T)
                and int(raw_pos[t]) >= cut_vocab
                and tok in last_seen
                and (t - last_seen[tok]) >= min_gap_abs
                and (cur_s - last_sess[tok]) >= min_session_gap
            ):
                cand_probes.append((t, tok))
            last_seen[tok] = t
            last_sess[tok] = cur_s
        if not cand_probes:
            continue
        probes = cand_probes[::max(1, len(cand_probes) // max_probes_per_conv)][:max_probes_per_conv]
        assert all(int(raw_pos[t]) >= cut_vocab for t, _ in probes), "Future vocab leakage in LoCoMo!"

        for t, target_tok in probes:
            nodes, idx, W = build_cooccurrence_matrix(items, t, window, GAMMA)
            if target_tok not in idx:
                continue
            o, last = build_trace_vector(items, t, nodes, idx, h_trace, BETA)
            elig = eligible_mask(nodes, last, t, h_trace, h_ref)
            ia = idx[target_tok]
            if not elig[ia] or int(elig.sum()) < 20:
                continue
            n_nodes = len(nodes)
            densities.append(float(np.count_nonzero(W > 0) / max(1, n_nodes * (n_nodes - 1))))

            s_tfidf = _score_sem_centroid(E_tfidf, nodes, o)
            s_neu = _score_sem_centroid(E_neu, nodes, o)
            s_graph_p = score_mechanism_p(W, o, L=L_DEPTH, lam=LAM)
            s_ppr = score_ppr(W, o, alpha=ALPHA)
            s_recv = score_recv_norm_p(W, o, L=L_DEPTH, lam=LAM)
            s_recv_tau = score_recv_norm_tau(W, o, L=L_DEPTH, lam=LAM, tau_mult=1.0)

            s_rew_acc = np.zeros_like(s_graph_p)
            for _ in range(3):
                W_rew, acc_r, ret_r = _rewire_degree_weight_preserving(W, rng, n_swaps_factor=n_swaps_factor)
                swap_rates.append(acc_r)
                edge_retentions.append(ret_r)
                s_rew_acc += score_mechanism_p(W_rew, o, L=L_DEPTH, lam=LAM)
            s_graph_rew = s_rew_acc / 3.0

            z_tfidf = _zscore_on_elig(s_tfidf, elig)
            z_neu = _zscore_on_elig(s_neu, elig)
            z_gp = _zscore_on_elig(s_graph_p, elig)
            z_rew = _zscore_on_elig(s_graph_rew, elig)

            scorers = {
                "sem_tfidf": s_tfidf,
                "sem_minilm": s_neu,
                "graph_p": s_graph_p,
                "graph_ppr": s_ppr,
                "graph_recv": s_recv,
                "graph_recv_tau": s_recv_tau,
                "graph_rewired": s_graph_rew,
                "hybrid_tfidf": 0.5 * z_tfidf + 0.5 * z_gp,
                "hybrid_minilm": 0.5 * z_neu + 0.5 * z_gp,
                "hybrid_minilm_rewired": 0.5 * z_neu + 0.5 * z_rew,
            }

            bfs = bfs_distances_from_trace(W, o)
            for bval in bfs[elig]:
                bfs_counts[int(bval)] += 1
            wp = walk_profile(W, o, L=L_DEPTH)
            cnts = np.bincount(items[:t], minlength=len(vocab) + 1)
            feats = np.column_stack([
                np.log1p([float(cnts[tok]) for tok in nodes]),
                np.log1p([float(t - last[tok]) for tok in nodes]),
                np.log1p([float(np.count_nonzero(W[i] > 0)) for i in range(n_nodes)]),
                np.log1p(W.sum(axis=1)),
                np.where(bfs >= 0, bfs.astype(float), 10.0),
            ])
            eidx = np.flatnonzero(elig)
            nidx = eidx[eidx != ia]
            if len(nidx) < 10:
                continue
            fz = (feats - feats[eidx].mean(0)) / np.where(feats[eidx].std(0) > 1e-9, feats[eidx].std(0), 1.0)
            rand_neg = int(rng.choice(nidx))

            coord_diff = np.max(np.abs(fz[nidx] - fz[ia]), axis=1)
            l2_5 = np.linalg.norm(fz[nidx] - fz[ia], axis=1)
            caliper_mask = (coord_diff <= caliper_inf) & (bfs[nidx] == bfs[ia])
            caliper_ok = bool(np.any(caliper_mask))
            wp_ok = False
            if caliper_ok:
                valid_pos = np.flatnonzero(caliper_mask)
                best_i = int(valid_pos[int(np.argmin(l2_5[valid_pos]))])
                matched_neg = int(nidx[best_i])
                wp_r = np.zeros_like(wp)
                for col_j in range(wp.shape[1]):
                    wp_r[eidx, col_j] = rankdata(wp[eidx, col_j]) / (len(eidx) + 1.0)
                wp_z = (wp_r - wp_r[eidx].mean(0)) / np.where(wp_r[eidx].std(0) > 1e-12, wp_r[eidx].std(0), 1.0)
                wp_coord = np.max(np.abs(wp_z[nidx[valid_pos]] - wp_z[ia]), axis=1)
                wt_diff = np.abs(fz[nidx[valid_pos], 3] - fz[ia, 3])
                dist_diff = np.abs(fz[nidx[valid_pos], 1] - fz[ia, 1])
                strict_mask = (wp_coord <= wp_rank_caliper) & (wt_diff <= wp_wt_caliper) & (dist_diff <= 0.35)
                if np.any(strict_mask):
                    wp_ok = True
                    sub = valid_pos[strict_mask]
                    l2_wp = np.linalg.norm(wp_z[nidx[sub]] - wp_z[ia], axis=1)
                    l2_joint = np.sqrt(l2_5[sub] ** 2 + l2_wp ** 2)
                    wp_neg = int(nidx[int(sub[int(np.argmin(l2_joint))])])
                else:
                    wp_neg = matched_neg
            else:
                matched_neg = int(nidx[int(np.argmin(l2_5))])
                wp_neg = matched_neg

            records.append({
                "doc": sid,
                "caliper_ok": caliper_ok,
                "wp_ok": wp_ok,
                "sem_gap_5obs": float(abs(z_neu[ia] - z_neu[matched_neg])),
                "sem_gap_wp": float(abs(z_neu[ia] - z_neu[wp_neg])),
                "feat_target": feats[ia].tolist(),
                "feat_rand": feats[rand_neg].tolist(),
                "feat_matched": feats[matched_neg].tolist(),
                "feat_wp": feats[wp_neg].tolist(),
                "wins_unmatched": {k: _win(sc, ia, rand_neg) for k, sc in scorers.items()},
                "wins_5obs": {k: _win(sc, ia, matched_neg) for k, sc in scorers.items()},
                "wins_wp": {k: _win(sc, ia, wp_neg) for k, sc in scorers.items()},
            })

    cal_recs = [r for r in records if r["caliper_ok"]]
    wp_recs = [r for r in records if r["wp_ok"]]
    disc_cal = [r for r in cal_recs if r["sem_gap_5obs"] <= 0.25]
    disc_wp = [r for r in wp_recs if r["sem_gap_wp"] <= 0.25]

    fnames = ("log_freq", "log_dist", "log_deg", "log_weight", "bfs_dist")
    def _smds(recs: list[dict], nf: str) -> dict:
        Xp = np.array([r["feat_target"] for r in recs])
        Xn = np.array([r[nf] for r in recs])
        return {fn: _smd(Xp[:, i], Xn[:, i]) for i, fn in enumerate(fnames)}

    mkeys = list(records[0]["wins_unmatched"].keys())
    tot_bfs = sum(bfs_counts.values())
    return {
        "dataset": "LoCoMo-10 (Maharana et al., ACL 2024)",
        "locomo_sha256_prefix": sha,
        "n_conversations": len(set(r["doc"] for r in records)),
        "params": {
            "window": window, "h_trace": h_trace, "h_ref": h_ref,
            "min_gap_abs": min_gap_abs, "min_session_gap": min_session_gap,
            "caliper_inf": caliper_inf, "wp_wt_caliper": wp_wt_caliper,
            "wp_rank_caliper": wp_rank_caliper, "n_swaps_factor": n_swaps_factor,
        },
        "strict_preprobe_vocab_verified": True,
        "n_probes_total": len(records),
        "n_probes_caliper": len(cal_recs),
        "caliper_retention": len(cal_recs) / max(1, len(records)),
        "n_probes_wp_strict": len(wp_recs),
        "wp_strict_retention": len(wp_recs) / max(1, len(records)),
        "n_sem_disconnect_5obs": len(disc_cal),
        "n_sem_disconnect_wp": len(disc_wp),
        "mean_graph_density": float(np.mean(densities)),
        "eligible_bfs_frac": {str(k): float(v / max(1, tot_bfs)) for k, v in sorted(bfs_counts.items())},
        "mean_oov_tfidf": float(np.mean(oov_tfidf)),
        "mean_oov_minilm": 0.0,
        "rewiring_diagnostics": {
            "n_swaps_factor": n_swaps_factor,
            "mean_swap_accept_rate": float(np.mean(swap_rates)),
            "mean_edge_retention_frac": float(np.mean(edge_retentions)),
        },
        "smd_before": _smds(records, "feat_rand"),
        "smd_5obs_caliper": _smds(cal_recs, "feat_matched"),
        "smd_wp_strict": _smds(wp_recs, "feat_wp"),
        "topology_only_logistic": {
            "unmatched": _eval_topo_logistic_lodo(records, "feat_rand"),
            "matched_5obs": _eval_topo_logistic_lodo(cal_recs, "feat_matched"),
            "matched_wp_strict": _eval_topo_logistic_lodo(wp_recs, "feat_wp"),
        },
        "unmatched_all": _summarize_with_binom(records, "wins_unmatched", mkeys),
        "matched_5obs_caliper": _summarize_with_binom(cal_recs, "wins_5obs", mkeys),
        "matched_wp_strict": _summarize_with_binom(wp_recs, "wins_wp", mkeys),
        "semantic_disconnect_5obs": _summarize_with_binom(disc_cal, "wins_5obs", mkeys) if disc_cal else {},
        "semantic_disconnect_wp": _summarize_with_binom(disc_wp, "wins_wp", mkeys) if disc_wp else {},
    }


def _load_gutenberg_tokens(nltk_dir: Path) -> dict[str, list[str]]:
    gdir = nltk_dir / "corpora" / "gutenberg"
    return {
        p.name: _tokenize_content(p.read_text(encoding="latin-1"))
        for p in sorted(gdir.glob("*.txt"))
    }


def collect_all_extension_vocab(nltk_dir: Path, locomo_json: Path) -> list[str]:
    """Collect the exact union of strictly pre-probe vocabularies across Gutenberg A/B/C and LoCoMo-10."""
    vocab_set: set[str] = set()
    all_18_tokens = _load_gutenberg_tokens(nltk_dir)
    for fid in CORPUS_FILES:
        toks = all_18_tokens[fid]
        for vpl, msl, vs in ((5000, 1800, 220), (12000, 3000, 400)):
            _, v, _, _ = _extract_prefix_vocab_stream(toks, vocab_prefix_len=vpl, max_stream_len=msl, vocab_size=vs)
            vocab_set.update(v)

    convs, _ = load_locomo_conversations(locomo_json)
    for c in convs:
        _, v, _, _, _ = _extract_locomo_prefix_stream(c["tokens"], c["session_ids"], vocab_size=260, min_count=2, skip_top=5)
        vocab_set.update(v)

    return sorted(vocab_set)


def build_minilm_vocab_cache(nltk_dir: Path, locomo_json: Path, cache_npz: Path,
                             model_cache_dir: Path = DEFAULT_CACHE_DIR) -> dict:
    words = collect_all_extension_vocab(nltk_dir, locomo_json)
    hashes = minilm_file_hashes(model_cache_dir)
    E = encode_texts_minilm(words, cache_dir=model_cache_dir)
    meta = {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": int(E.shape[1]),
        "n_words": len(words),
        "model_file_sha256_prefix": hashes,
    }
    save_cached_embeddings(cache_npz, words, E, meta)
    return meta


def run_all_extensions(root: Path, *, rebuild_cache: bool = False) -> dict:
    nltk_dir = root / "code" / "ivrc_r9" / "data" / "nltk_data"
    locomo_json = root / "code" / "ivrc_r9" / "data" / "locomo10.json"
    cache_npz = root / "code" / "ivrc_r9" / "data" / "minilm_vocab_cache.npz"
    out_path = root / "revision_2026-11-30" / "results" / "exp3_extensions_audit.json"

    if rebuild_cache or not cache_npz.exists():
        build_minilm_vocab_cache(nltk_dir, locomo_json, cache_npz)

    emb_lookup, emb_meta = load_cached_embeddings(cache_npz)

    import nltk
    nltk.data.path.insert(0, str(nltk_dir))
    from nltk.corpus import gutenberg
    all_18_tokens = {fid: _tokenize_content(gutenberg.raw(fid)) for fid in gutenberg.fileids()}

    gut_a = _run_gutenberg_minilm_regime(
        all_18_tokens, emb_lookup,
        regime="general_nontrace_dense", min_gap_frac=None, min_gap_abs=50,
        window=10, h_trace=50, h_ref=20, vocab_prefix_len=5000, max_stream_len=1800,
        vocab_size=220, n_swaps_factor=10, seed_base=41000,
    )
    gut_b = _run_gutenberg_minilm_regime(
        all_18_tokens, emb_lookup,
        regime="far_callback_dense", min_gap_frac=0.35, min_gap_abs=50,
        window=10, h_trace=50, h_ref=20, vocab_prefix_len=5000, max_stream_len=1800,
        vocab_size=220, n_swaps_factor=10, seed_base=31000,
    )
    gut_c = _run_gutenberg_minilm_regime(
        all_18_tokens, emb_lookup,
        regime="sparse_multihop_general", min_gap_frac=None, min_gap_abs=15,
        window=4, h_trace=15, h_ref=15, vocab_prefix_len=12000, max_stream_len=3000,
        vocab_size=400, n_swaps_factor=8, seed_base=51000,
    )

    locomo_res = run_locomo_audit(locomo_json, emb_lookup)
    locomo_tight = run_locomo_audit(locomo_json, emb_lookup, wp_rank_caliper=0.15)

    result = {
        "experiment": "exp3_extensions_neural_and_locomo_r10_1",
        "neural_encoder": emb_meta,
        "gutenberg_minilm": {
            "regime_a_general_nontrace": gut_a,
            "regime_b_far_callback": gut_b,
            "regime_c_sparse_multihop": gut_c,
        },
        "locomo10_audit": locomo_res,
        "locomo10_wp_tight_015": {
            "wp_rank_caliper": 0.15,
            "n_probes_wp_strict": locomo_tight["n_probes_wp_strict"],
            "wp_strict_retention": locomo_tight["wp_strict_retention"],
            "smd_wp_strict": locomo_tight["smd_wp_strict"],
            "topology_only_logistic": locomo_tight["topology_only_logistic"]["matched_wp_strict"],
            "matched_wp_strict": locomo_tight["matched_wp_strict"],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cache-only", action="store_true")
    ap.add_argument("--rebuild-cache", action="store_true")
    args = ap.parse_args()
    root_dir = Path(__file__).resolve().parents[2]
    if args.build_cache_only:
        meta = build_minilm_vocab_cache(
            root_dir / "code" / "ivrc_r9" / "data" / "nltk_data",
            root_dir / "code" / "ivrc_r9" / "data" / "locomo10.json",
            root_dir / "code" / "ivrc_r9" / "data" / "minilm_vocab_cache.npz",
        )
        print("Built MiniLM vocab cache:", json.dumps(meta, indent=2))
    else:
        res = run_all_extensions(root_dir, rebuild_cache=args.rebuild_cache)
        print("=== GUTENBERG-12 FROZEN MINILM-L6-v2 ===")
        for rk, r in res["gutenberg_minilm"].items():
            print(f"\n[{rk}] n={r['n_probes_total']}, 5obs={r['n_probes_caliper']} ({100*r['caliper_retention']:.1f}%), "
                  f"wp*={r['n_probes_wp_strict']} ({100*r['wp_strict_retention']:.1f}%), dis5={r['n_sem_disconnect_5obs']}, disWP={r['n_sem_disconnect_wp']}")
            for st in ("unmatched_all", "matched_5obs_caliper", "matched_wp_strict", "semantic_disconnect_5obs"):
                d = r[st]
                s = "  ".join(f"{k}:{d[k]['win_rate']:.3f}[{d[k]['ci95'][0]:.2f},{d[k]['ci95'][1]:.2f}]"
                              for k in ("sem_minilm", "graph_p", "graph_ppr", "graph_recv", "hybrid_minilm", "hybrid_minilm_rewired"))
                print(f"  {st:24s} | {s}")

        lc = res["locomo10_audit"]
        print(f"\n=== LOCOMO-10 AUDIT (convs={lc['n_conversations']}, n={lc['n_probes_total']}, "
              f"5obs={lc['n_probes_caliper']} [{100*lc['caliper_retention']:.1f}%], "
              f"wp*={lc['n_probes_wp_strict']} [{100*lc['wp_strict_retention']:.1f}%], "
              f"dis5={lc['n_sem_disconnect_5obs']}, disWP={lc['n_sem_disconnect_wp']}) ===")
        print(f"  density={lc['mean_graph_density']:.3f}, bfs={lc['eligible_bfs_frac']}, "
              f"rew_acc={lc['rewiring_diagnostics']['mean_swap_accept_rate']:.3f}, "
              f"rew_ret={lc['rewiring_diagnostics']['mean_edge_retention_frac']:.3f}")
        print(f"  maxSMD: unm={max(lc['smd_before'].values()):.3f}, 5obs={max(lc['smd_5obs_caliper'].values()):.3f}, wp*={max(lc['smd_wp_strict'].values()):.3f}")
        tl = lc["topology_only_logistic"]
        print(f"  Topo-Log: unm={tl['unmatched']['win_rate']:.3f}, 5obs={tl['matched_5obs']['win_rate']:.3f}, wp*={tl['matched_wp_strict']['win_rate']:.3f}")
        for st in ("unmatched_all", "matched_5obs_caliper", "matched_wp_strict", "semantic_disconnect_5obs"):
            d = lc[st]
            s = "  ".join(f"{k}:{d[k]['win_rate']:.3f}[{d[k]['ci95'][0]:.2f},{d[k]['ci95'][1]:.2f}]"
                          for k in ("sem_tfidf", "sem_minilm", "graph_p", "graph_ppr", "graph_recv", "graph_recv_tau", "graph_rewired", "hybrid_minilm", "hybrid_minilm_rewired"))
            print(f"  {st:24s} | {s}")
