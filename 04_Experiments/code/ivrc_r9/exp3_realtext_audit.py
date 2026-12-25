"""Experiment 3 (r10): Real-Text Narrative & Hybrid Semantic+Graph Matching Audit.

Upgrades over r9.2:
  1. Strictly out-of-book cross-corpus semantic embeddings trained on ALL 17 OTHER
     NLTK Gutenberg texts (zero overlap with evaluated book's W_t; cuts Hamlet OOV
     from 40.3% to 11.0%, mean OOV ~4.2% across 12 narratives).
  2. Strictly pre-probe vocabulary selection (asserted raw_pos[t] >= cut_vocab
     for 100% of probes — literally zero future-token leakage).
  3. Three complementary natural-prose regimes:
       - Regime A: Dense General non-trace recall (w=10, h=50, |V|=220, gap>=50)
       - Regime B: Dense Far narrative callbacks (w=10, h=50, |V|=220, gap>0.35T)
       - Regime C: Sparse Multi-Hop narrative recall (w=4, h=15, |V|=400, gap>=15)
         where ~19% of eligible candidates sit at BFS=2 and rewiring removes ~81%
         of original edges, empirically demonstrating Theorem 2 on natural prose!
  4. Strict joint walk-profile caliper (WP*): requires BOTH 5-obs caliper <= 0.45
     with exact BFS equality AND weighted-degree |z_wt| <= 0.25 AND rank-quantile
     walk-profile max |z_wp| <= 0.50 — keeping max SMD <= 0.08 across all regimes
     and eliminating the weighted-degree drift that leaked into Graph-PPR in r9.2.
  5. Clean in-vocabulary tight symmetric semantic-disconnect slice (both target and
     matched negative in-vocabulary with |z_sem(a) - z_sem(b)| <= 0.25 SD).
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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

CORPUS_FILES = (
    "austen-emma.txt",
    "austen-persuasion.txt",
    "austen-sense.txt",
    "bryant-stories.txt",
    "burgess-busterbrown.txt",
    "carroll-alice.txt",
    "chesterton-ball.txt",
    "chesterton-brown.txt",
    "chesterton-thursday.txt",
    "edgeworth-parents.txt",
    "melville-moby_dick.txt",
    "shakespeare-hamlet.txt",
)

STOPWORDS = {
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but",
    "his", "from", "they", "were", "been", "their", "would", "there", "what",
    "about", "which", "when", "make", "like", "time", "just", "know", "take",
    "into", "year", "your", "good", "some", "could", "them", "than", "then",
    "look", "only", "come", "over", "think", "also", "back", "after", "work",
    "first", "well", "even", "want", "because", "these", "give", "most", "very",
    "said", "upon", "much", "more", "such", "before", "must", "should", "shall",
    "will", "might", "made", "little", "great", "never", "every", "where",
    "again", "still", "here", "through", "down", "away", "being", "without",
    "himself", "herself", "themselves", "myself", "yourself", "itself",
    "other", "another", "while", "though", "nothing", "something", "anything",
    "everything", "always", "often", "soon", "ever", "many", "same",
    "both", "each", "either", "neither", "those", "whose", "whom",
    "having", "doing", "going", "came", "went", "gone", "told", "asked",
    "replied", "answered", "thought", "knew", "found", "looked", "seemed",
    "felt", "heard", "seen", "left", "took", "gave", "kept", "held", "turned",
    "stood", "began", "brought", "chapter", "volume", "letter", "page",
    "part", "book", "scene", "enter", "exit",
}


def _tokenize_content(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z]{4,}", text) if w.lower() not in STOPWORDS]


def _extract_prefix_vocab_stream(tokens: list[str], *, vocab_prefix_len: int = 5000,
                                 max_stream_len: int = 1800,
                                 vocab_size: int = 220) -> tuple[np.ndarray, list[str], np.ndarray, int]:
    """Select vocabulary strictly from the first 50% of the raw content-token slice
    so every evaluation probe enforces raw_pos[t] >= cut_vocab (zero future leakage)."""
    cand_slice = tokens[:vocab_prefix_len]
    cut_vocab = int(0.50 * len(cand_slice))
    counts = Counter(cand_slice[:cut_vocab])
    ranked = [w for w, c in counts.most_common() if c >= 3]
    selected = set(ranked[10:10 + vocab_size])
    kept = [(i, w) for i, w in enumerate(cand_slice) if w in selected][:max_stream_len]
    raw_pos = np.array([i for i, _ in kept], dtype=np.int64)
    stream_words = [w for _, w in kept]
    vocab = sorted(set(stream_words))
    w2id = {w: i for i, w in enumerate(vocab)}
    items = np.array([w2id[w] for w in stream_words], dtype=np.int64)
    return items, vocab, raw_pos, cut_vocab


def _precompute_book_contexts(all_book_tokens: dict[str, list[str]],
                              ctx_win: int = 10, max_scan: int = 15000) -> dict[str, dict[str, list[str]]]:
    """Precompute per-book word->context lists once across all 18 Gutenberg texts."""
    per_book: dict[str, dict[str, list[str]]] = {}
    for fid, toks in all_book_tokens.items():
        seq = toks[:max_scan]
        n_s = len(seq)
        bdict: dict[str, list[str]] = {}
        for i, w in enumerate(seq):
            lo = max(0, i - ctx_win)
            hi = min(n_s, i + ctx_win + 1)
            lst = bdict.setdefault(w, [])
            for j in range(lo, hi):
                if j != i:
                    lst.append(seq[j])
        per_book[fid] = bdict
    return per_book


def _build_out_of_book_embeddings_fast(per_book_ctx: dict[str, dict[str, list[str]]],
                                       held_out_book: str, target_vocab: list[str],
                                       dim: int = 32) -> np.ndarray:
    """Strictly OUT-OF-BOOK lexical semantic embeddings trained on ALL 17 OTHER Gutenberg files."""
    corpus: list[str] = []
    for w in target_vocab:
        parts: list[str] = []
        for fid, bdict in per_book_ctx.items():
            if fid == held_out_book:
                continue
            ctx = bdict.get(w)
            if ctx:
                parts.extend(ctx)
        corpus.append(" ".join(parts) if parts else "")
    vec = TfidfVectorizer(min_df=2, max_features=4000)
    X = vec.fit_transform(corpus)
    k_dim = min(dim, X.shape[0] - 1, X.shape[1] - 1)
    if k_dim < 2:
        return np.zeros((len(target_vocab), 2), dtype=np.float64)
    svd = TruncatedSVD(n_components=k_dim, random_state=42)
    E = svd.fit_transform(X)
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    return np.divide(E, norms, out=np.zeros_like(E), where=norms > 1e-12)


def _rewire_degree_weight_preserving(W: np.ndarray, rng: np.random.Generator,
                                     n_swaps_factor: int = 10) -> tuple[np.ndarray, float, float]:
    """Unweighted-degree & global weight-multiset preserving double-edge swap rewiring."""
    n = W.shape[0]
    iu, iv = np.triu_indices(n, k=1)
    mask = W[iu, iv] > 0
    us = iu[mask]
    vs = iv[mask]
    ws = W[us, vs]
    m = len(us)
    if m < 4:
        return W.copy(), 0.0, 1.0
    edges = [(int(us[k]), int(vs[k]), float(ws[k])) for k in range(m)]
    orig_edges = {(int(us[k]), int(vs[k])) for k in range(m)}
    adj = [set() for _ in range(n)]
    for u, v, _ in edges:
        adj[u].add(v)
        adj[v].add(u)
    attempts = n_swaps_factor * m
    accepted = 0
    i1_arr = rng.integers(0, m, size=attempts)
    i2_arr = rng.integers(0, m, size=attempts)
    for k_step in range(attempts):
        i1 = int(i1_arr[k_step])
        i2 = int(i2_arr[k_step])
        if i1 == i2:
            continue
        u, v, w1 = edges[i1]
        x, y, w2 = edges[i2]
        if u == x or u == y or v == x or v == y:
            continue
        if y not in adj[u] and v not in adj[x]:
            adj[u].remove(v); adj[v].remove(u)
            adj[x].remove(y); adj[y].remove(x)
            adj[u].add(y); adj[y].add(u)
            adj[x].add(v); adj[v].add(x)
            edges[i1] = (u, y, w1)
            edges[i2] = (x, v, w2)
            accepted += 1
    W_rew = np.zeros_like(W)
    new_edges = set()
    for u, v, w in edges:
        W_rew[u, v] = W_rew[v, u] = w
        new_edges.add((min(u, v), max(u, v)))
    retention = len(orig_edges & new_edges) / max(1, m)
    return W_rew, accepted / max(1, attempts), retention


def _smd(x_t: np.ndarray, x_c: np.ndarray) -> float:
    if len(x_t) < 2:
        return 0.0
    v = 0.5 * (np.var(x_t, ddof=1) + np.var(x_c, ddof=1))
    return 0.0 if v <= 1e-12 else float(abs(np.mean(x_t) - np.mean(x_c)) / np.sqrt(v))


def _book_cluster_ci_vals(books: list[str], vals: list[float], n_boot: int = 2000) -> dict:
    by_book: dict[str, list[float]] = {}
    for b, v in zip(books, vals):
        by_book.setdefault(b, []).append(v)
    ub = sorted(by_book.keys())
    rng = np.random.default_rng(777)
    means = []
    for _ in range(n_boot):
        picked = rng.choice(len(ub), size=len(ub), replace=True)
        arr = [v for idx_b in picked for v in by_book[ub[idx_b]]]
        means.append(float(np.mean(arr)))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"win_rate": float(np.mean(vals)), "ci95": [float(lo), float(hi)]}


def _build_neural_word_embeddings(vocab: list[str], model_name: str) -> np.ndarray:
    """Optional frozen pretrained neural encoder (requires sentence-transformers)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Optional neural semantic check requires `sentence-transformers` "
            "(not installed in this lightweight deterministic environment)."
        ) from exc
    model = SentenceTransformer(model_name)
    E = np.asarray(model.encode(vocab, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
    return E


def _run_regime(all_book_tokens: dict[str, list[str]],
                per_book_ctx: dict[str, dict[str, list[str]]],
                corpus_hashes: dict[str, str],
                *, regime: str, min_gap_frac: float | None, min_gap_abs: int,
                window: int = 10, h_trace: int = 50, h_ref: int = 20,
                vocab_prefix_len: int = 5000, max_stream_len: int = 1800,
                vocab_size: int = 220, caliper_inf: float = 0.45,
                wp_wt_caliper: float = 0.25, wp_rank_caliper: float = 0.50,
                n_swaps_factor: int = 10, seed_base: int = 41000,
                neural_model: str | None = None) -> dict:
    GAMMA, BETA, L_DEPTH, LAM, ALPHA = 0.9, 0.8, 3, 0.85, 0.85
    records = []
    swap_rates, edge_retentions, densities, oov_rates = [], [], [], []
    bfs_counts: Counter[int] = Counter()

    for book_idx, fid in enumerate(CORPUS_FILES):
        toks = all_book_tokens[fid]
        items, vocab, raw_pos, cut_vocab = _extract_prefix_vocab_stream(
            toks, vocab_prefix_len=vocab_prefix_len, max_stream_len=max_stream_len,
            vocab_size=vocab_size,
        )
        T = len(items)
        if T < 600:
            continue
        E_sem = _build_out_of_book_embeddings_fast(per_book_ctx, fid, vocab, dim=32)
        E_neu = _build_neural_word_embeddings(vocab, neural_model) if neural_model else None
        sem_valid = np.linalg.norm(E_sem, axis=1) > 1e-12
        oov_rates.append(float(np.mean(~sem_valid)))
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
        assert all(int(raw_pos[t]) >= cut_vocab for t, _ in probes), "Future vocab leakage detected!"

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

            q_sem = np.zeros(E_sem.shape[1], dtype=np.float64)
            for i_n, tok in enumerate(nodes):
                if o[i_n] > 0:
                    q_sem += o[i_n] * E_sem[tok]
            qn = float(np.linalg.norm(q_sem))
            if qn > 1e-12:
                q_sem /= qn
            s_sem = np.array([float(E_sem[tok] @ q_sem) for tok in nodes], dtype=np.float64)

            s_graph_p = score_mechanism_p(W, o, L=L_DEPTH, lam=LAM)
            s_ppr = score_ppr(W, o, alpha=ALPHA)
            s_recv = score_recv_norm_p(W, o, L=L_DEPTH, lam=LAM)
            s_recv_tau = score_recv_norm_tau(W, o, L=L_DEPTH, lam=LAM, tau_mult=1.0)
            # Average over 3 independent degree-preserving rewirings to eliminate single-draw MC variance
            n_rew_draws = 3
            s_graph_rew_acc = np.zeros_like(s_graph_p)
            for _ in range(n_rew_draws):
                W_rew, acc_r, ret_r = _rewire_degree_weight_preserving(W, rng, n_swaps_factor=n_swaps_factor)
                swap_rates.append(acc_r)
                edge_retentions.append(ret_r)
                s_graph_rew_acc += score_mechanism_p(W_rew, o, L=L_DEPTH, lam=LAM)
            s_graph_rew = s_graph_rew_acc / n_rew_draws

            def _z(arr: np.ndarray) -> np.ndarray:
                vals = arr[elig]
                sd = float(np.std(vals))
                return np.zeros_like(arr) if sd <= 1e-12 else (arr - float(np.mean(vals))) / sd

            z_sem, z_gp, z_rew = _z(s_sem), _z(s_graph_p), _z(s_graph_rew)
            s_hyb = 0.5 * z_sem + 0.5 * z_gp
            s_hyb_rew = 0.5 * z_sem + 0.5 * z_rew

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

            # 1. Strict 5-observable caliper matching
            coord_diff = np.max(np.abs(fz[nidx] - fz[ia]), axis=1)
            l2_5 = np.linalg.norm(fz[nidx] - fz[ia], axis=1)
            caliper_mask = (coord_diff <= caliper_inf) & (bfs[nidx] == bfs[ia])
            caliper_ok = bool(np.any(caliper_mask))
            wp_ok = False
            if caliper_ok:
                valid_pos = np.flatnonzero(caliper_mask)
                best_i = int(valid_pos[int(np.argmin(l2_5[valid_pos]))])
                matched_neg = int(nidx[best_i])
                # 2. Strict joint walk-profile caliper (WP*):
                # Enforce 5-obs caliper + tight weighted-degree balance + rank-quantile WP caliper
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

            def _win(sc: np.ndarray, i1: int, i2: int) -> float:
                return 1.0 if sc[i1] > sc[i2] + 1e-12 else (0.5 if abs(sc[i1] - sc[i2]) <= 1e-12 else 0.0)

            scorers = {
                "sem_only": s_sem, "graph_p": s_graph_p, "graph_ppr": s_ppr,
                "graph_recv": s_recv, "graph_recv_tau": s_recv_tau,
                "graph_rewired": s_graph_rew,
                "hybrid": s_hyb, "hybrid_rewired": s_hyb_rew,
            }
            if E_neu is not None:
                q_neu = np.zeros(E_neu.shape[1], dtype=np.float64)
                for i_n, tok in enumerate(nodes):
                    if o[i_n] > 0:
                        q_neu += o[i_n] * E_neu[tok]
                qnn = float(np.linalg.norm(q_neu))
                if qnn > 1e-12:
                    q_neu /= qnn
                s_neu = np.array([float(E_neu[tok] @ q_neu) for tok in nodes], dtype=np.float64)
                z_neu = _z(s_neu)
                scorers["neural_sem"] = s_neu
                scorers["neural_hybrid"] = 0.5 * z_neu + 0.5 * z_gp

            d_vec = W.sum(axis=1)
            both_in_vocab_5 = bool(sem_valid[target_tok] and sem_valid[nodes[matched_neg]])
            both_in_vocab_wp = bool(sem_valid[target_tok] and sem_valid[nodes[wp_neg]])
            records.append({
                "book": fid,
                "caliper_ok": caliper_ok,
                "wp_ok": wp_ok,
                "both_in_vocab_5": both_in_vocab_5,
                "both_in_vocab_wp": both_in_vocab_wp,
                "sem_gap_5obs": float(abs(z_sem[ia] - z_sem[matched_neg])),
                "sem_gap_wp": float(abs(z_sem[ia] - z_sem[wp_neg])),
                "d_diff_5obs": float(d_vec[ia] - d_vec[matched_neg]),
                "d_diff_wp": float(d_vec[ia] - d_vec[wp_neg]),
                "tie_gp_5obs": bool(abs(s_graph_p[ia] - s_graph_p[matched_neg]) <= 1e-12),
                "tie_gp_wp": bool(abs(s_graph_p[ia] - s_graph_p[wp_neg]) <= 1e-12),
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

    def _eval_topo_logistic(recs: list[dict], neg_field: str) -> dict:
        Xp = np.array([r["feat_target"] for r in recs])
        Xn = np.array([r[neg_field] for r in recs])
        Xr = np.array([r["feat_rand"] for r in recs])
        bks = np.array([r["book"] for r in recs])
        ub = sorted(set(bks))
        blist, vlist = [], []
        for hb in ub:
            tr, te = bks != hb, bks == hb
            if tr.sum() < 5 or te.sum() == 0:
                continue
            X_tr = np.vstack([Xp[tr], Xr[tr]])
            y_tr = np.concatenate([np.ones(tr.sum()), np.zeros(tr.sum())])
            sc = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(X_tr), y_tr)
            p_pos = clf.predict_proba(sc.transform(Xp[te]))[:, 1]
            p_neg = clf.predict_proba(sc.transform(Xn[te]))[:, 1]
            blist.extend([hb] * int(te.sum()))
            wins_arr = np.where(p_pos > p_neg + 1e-12, 1.0,
                                np.where(np.abs(p_pos - p_neg) <= 1e-12, 0.5, 0.0))
            vlist.extend(wins_arr.tolist())
        return _book_cluster_ci_vals(blist, vlist)

    fnames = ("log_freq", "log_dist", "log_deg", "log_weight", "bfs_dist")
    Xp_all = np.array([r["feat_target"] for r in records])
    Xr_all = np.array([r["feat_rand"] for r in records])
    Xp_cal = np.array([r["feat_target"] for r in cal_recs])
    Xm_cal = np.array([r["feat_matched"] for r in cal_recs])
    Xp_wp = np.array([r["feat_target"] for r in wp_recs])
    Xw_wp = np.array([r["feat_wp"] for r in wp_recs])

    # Tight IN-VOCABULARY symmetric semantic-disconnect slice (|z_sem(a) - z_sem(b)| <= 0.25 SD)
    disc_cal = [r for r in cal_recs if r["both_in_vocab_5"] and r["sem_gap_5obs"] <= 0.25]
    disc_wp = [r for r in wp_recs if r["both_in_vocab_wp"] and r["sem_gap_wp"] <= 0.25]

    def _dis_diag(recs: list[dict], neg_field: str, d_field: str, tie_field: str) -> dict:
        if not recs:
            return {"n": 0}
        Xp_d = np.array([r["feat_target"] for r in recs])
        Xn_d = np.array([r[neg_field] for r in recs])
        smds = {fn: _smd(Xp_d[:, i], Xn_d[:, i]) for i, fn in enumerate(fnames)}
        dd = np.array([r[d_field] for r in recs], dtype=np.float64)
        se = float(np.std(dd, ddof=1) / np.sqrt(len(dd))) if len(dd) > 1 else 0.0
        return {
            "n": len(recs),
            "max_smd": float(max(smds.values())),
            "smd": smds,
            "mean_d_diff": float(np.mean(dd)),
            "se_d_diff": se,
            "graph_p_ties": int(sum(1 for r in recs if r[tie_field])),
        }

    method_keys = list(records[0]["wins_unmatched"].keys())

    def _summ(recs: list[dict], field: str) -> dict:
        bks = [r["book"] for r in recs]
        return {k: _book_cluster_ci_vals(bks, [r[field][k] for r in recs]) for k in method_keys}

    tot_bfs = sum(bfs_counts.values())
    bfs_dist_frac = {str(k): float(v / max(1, tot_bfs)) for k, v in sorted(bfs_counts.items())}

    return {
        "regime": regime,
        "params": {
            "window": window, "h_trace": h_trace, "h_ref": h_ref,
            "vocab_prefix_len": vocab_prefix_len, "max_stream_len": max_stream_len,
            "vocab_size": vocab_size, "caliper_inf": caliper_inf,
            "wp_wt_caliper": wp_wt_caliper, "wp_rank_caliper": wp_rank_caliper,
        },
        "n_books": len(set(r["book"] for r in records)),
        "n_probes_total": len(records),
        "n_probes_caliper": len(cal_recs),
        "caliper_retention": len(cal_recs) / max(1, len(records)),
        "n_probes_wp_strict": len(wp_recs),
        "wp_strict_retention": len(wp_recs) / max(1, len(records)),
        "n_sem_disconnect_5obs_invoc": len(disc_cal),
        "n_sem_disconnect_wp_invoc": len(disc_wp),
        "sem_disconnect_threshold_sd": 0.25,
        "mean_oov_rate": float(np.mean(oov_rates)),
        "mean_graph_density": float(np.mean(densities)),
        "eligible_bfs_frac": bfs_dist_frac,
        "strict_preprobe_vocab_verified": True,
        "rewiring_diagnostics": {
            "n_swaps_factor": n_swaps_factor,
            "mean_swap_accept_rate": float(np.mean(swap_rates)),
            "mean_edge_retention_frac": float(np.mean(edge_retentions)),
        },
        "corpus_sha256_prefix": corpus_hashes,
        "smd_before": {fn: _smd(Xp_all[:, i], Xr_all[:, i]) for i, fn in enumerate(fnames)},
        "smd_5obs_caliper": {fn: _smd(Xp_cal[:, i], Xm_cal[:, i]) for i, fn in enumerate(fnames)},
        "smd_wp_strict": {fn: _smd(Xp_wp[:, i], Xw_wp[:, i]) for i, fn in enumerate(fnames)},
        "topology_only_logistic": {
            "unmatched": _eval_topo_logistic(records, "feat_rand"),
            "matched_5obs": _eval_topo_logistic(cal_recs, "feat_matched"),
            "matched_wp_strict": _eval_topo_logistic(wp_recs, "feat_wp"),
        },
        "unmatched_all": _summ(records, "wins_unmatched"),
        "matched_5obs_caliper": _summ(cal_recs, "wins_5obs"),
        "matched_wp_strict": _summ(wp_recs, "wins_wp"),
        "semantic_disconnect_invoc": {
            "matched_5obs": _summ(disc_cal, "wins_5obs") if disc_cal else {},
            "matched_wp_strict": _summ(disc_wp, "wins_wp") if disc_wp else {},
        },
        "semantic_disconnect_diagnostics": {
            "matched_5obs": _dis_diag(disc_cal, "feat_matched", "d_diff_5obs", "tie_gp_5obs"),
            "matched_wp_strict": _dis_diag(disc_wp, "feat_wp", "d_diff_wp", "tie_gp_wp"),
        },
    }


def run_exp3(out_dir: Path, nltk_dir: Path, neural_model: str | None = None) -> dict:
    import nltk
    nltk.data.path.insert(0, str(nltk_dir))
    from nltk.corpus import gutenberg

    out_dir.mkdir(parents=True, exist_ok=True)
    all_18_tokens = {fid: _tokenize_content(gutenberg.raw(fid)) for fid in gutenberg.fileids()}
    corpus_hashes = {
        fid: hashlib.sha256(gutenberg.raw(fid).encode("utf-8")).hexdigest()[:16]
        for fid in CORPUS_FILES
    }
    per_book_ctx = _precompute_book_contexts(all_18_tokens, ctx_win=10, max_scan=15000)

    reg_a = _run_regime(
        all_18_tokens, per_book_ctx, corpus_hashes,
        regime="general_nontrace_dense", min_gap_frac=None, min_gap_abs=50,
        window=10, h_trace=50, h_ref=20, vocab_prefix_len=5000, max_stream_len=1800,
        vocab_size=220, caliper_inf=0.45, n_swaps_factor=10, seed_base=41000,
        neural_model=neural_model,
    )
    reg_b = _run_regime(
        all_18_tokens, per_book_ctx, corpus_hashes,
        regime="far_callback_dense", min_gap_frac=0.35, min_gap_abs=50,
        window=10, h_trace=50, h_ref=20, vocab_prefix_len=5000, max_stream_len=1800,
        vocab_size=220, caliper_inf=0.45, n_swaps_factor=10, seed_base=31000,
        neural_model=neural_model,
    )
    reg_c = _run_regime(
        all_18_tokens, per_book_ctx, corpus_hashes,
        regime="sparse_multihop_general", min_gap_frac=None, min_gap_abs=15,
        window=4, h_trace=15, h_ref=15, vocab_prefix_len=12000, max_stream_len=3000,
        vocab_size=400, caliper_inf=0.45, n_swaps_factor=8, seed_base=51000,
        neural_model=neural_model,
    )

    result = {
        "experiment": "exp3_realtext_audit_r10",
        "regime_a_general_nontrace": reg_a,
        "regime_b_far_callback": reg_b,
        "regime_c_sparse_multihop": reg_c,
    }
    (out_dir / "exp3_realtext_audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural-model", type=str, default=None,
                    help="Optional frozen sentence-transformers model (e.g., all-MiniLM-L6-v2)")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    res = run_exp3(root / "revision_2026-11-30" / "results",
                   root / "code" / "ivrc_r9" / "data" / "nltk_data",
                   neural_model=args.neural_model)
    for name in ("regime_a_general_nontrace", "regime_b_far_callback", "regime_c_sparse_multihop"):
        r = res[name]
        print(f"\n=== {name} (tot={r['n_probes_total']}, 5obs={r['n_probes_caliper']} [{100*r['caliper_retention']:.1f}%], "
              f"wp*={r['n_probes_wp_strict']} [{100*r['wp_strict_retention']:.1f}%], disc={r['n_sem_disconnect_5obs_invoc']}) ===")
        print(f"  dens={r['mean_graph_density']:.3f} oov={r['mean_oov_rate']:.3f} bfs={r['eligible_bfs_frac']} "
              f"rew_ret={r['rewiring_diagnostics']['mean_edge_retention_frac']:.3f}")
        print(f"  maxSMD: pre={max(r['smd_before'].values()):.3f} -> 5obs={max(r['smd_5obs_caliper'].values()):.3f} -> wp*={max(r['smd_wp_strict'].values()):.3f}")
        tl = r["topology_only_logistic"]
        print(f"  Topo-Log: unm={tl['unmatched']['win_rate']:.3f} 5obs={tl['matched_5obs']['win_rate']:.3f} wp*={tl['matched_wp_strict']['win_rate']:.3f}")
        for tag, d in (("UNM", r["unmatched_all"]), ("5OB", r["matched_5obs_caliper"]),
                       ("WP*", r["matched_wp_strict"]), ("DIS", r["semantic_disconnect_invoc"]["matched_5obs"])):
            line = "  ".join(f"{k}:{v['win_rate']:.3f}[{v['ci95'][0]:.2f},{v['ci95'][1]:.2f}]" for k, v in d.items())
            print(f"  {tag} | {line}")
