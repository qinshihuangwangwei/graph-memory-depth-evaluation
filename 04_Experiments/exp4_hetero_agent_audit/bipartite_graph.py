"""Strict Entity-Utterance Bipartite Graph G = (V_utt U V_ent, E, W).

Node indexing convention:
  - Indices [0, n_utt)           : Utterance nodes V_utt (ordered chronologically by turn_idx)
  - Indices [n_utt, n_utt+n_ent) : Entity/concept nodes V_ent (sorted lexicographically)

Hard structural invariants:
  - Strictly bipartite: W[0:n_utt, 0:n_utt] == 0 and W[n_utt:, n_utt:] == 0.
  - Strictly symmetric: W == W^T, W_{ue} = W_{eu} = B_{ue} >= 0.
  - Primary edge weight: B_{ue} = tf(u, e) in Z_{>=0} (integer mention multiplicity).
  - Ablation edge weight: B_{ue} = I[tf(u, e) > 0] in {0, 1} (binary).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse


@dataclass
class BipartiteMemoryGraph:
    """Sparse Entity-Utterance bipartite graph for one conversation."""

    sample_id: str
    weight_mode: str  # 'tf' | 'binary'
    n_utt: int
    n_ent: int
    entities: tuple[str, ...]
    entity_to_local_idx: dict[str, int]
    B: sparse.csr_matrix            # shape (n_utt, n_ent), float64
    W: sparse.csr_matrix            # shape (n_utt+n_ent, n_utt+n_ent), symmetric float64
    deg_unw: np.ndarray             # shape (n_total,), unweighted degree
    deg_w: np.ndarray               # shape (n_total,), weighted degree d_v = sum_u W_{vu}
    P: sparse.csr_matrix            # row-stochastic D^+ W (zero rows for isolated nodes)
    P_T: sparse.csr_matrix          # P^T cached in CSR for fast diffusion SpMV

    @property
    def n_total(self) -> int:
        return self.n_utt + self.n_ent

    def summary_stats(self) -> dict[str, Any]:
        utt_unw = self.deg_unw[: self.n_utt]
        utt_w = self.deg_w[: self.n_utt]
        ent_unw = self.deg_unw[self.n_utt :]
        ent_w = self.deg_w[self.n_utt :]
        n_edges = int(self.B.nnz)
        total_weight = float(self.B.sum())
        corr_utt = (
            float(np.corrcoef(utt_unw, utt_w)[0, 1])
            if np.std(utt_unw) > 1e-12 and np.std(utt_w) > 1e-12
            else 1.0
        )
        pos_all = self.deg_w[self.deg_w > 0]
        pos_utt = utt_w[utt_w > 0]
        pos_ent = ent_w[ent_w > 0]
        return {
            "sample_id": self.sample_id,
            "weight_mode": self.weight_mode,
            "n_utt": self.n_utt,
            "n_ent": self.n_ent,
            "n_total": self.n_total,
            "n_edges": n_edges,
            "total_edge_weight": total_weight,
            "bipartite_density": float(n_edges / max(1, self.n_utt * self.n_ent)),
            "isolated_utt_count": int(np.sum(utt_unw == 0)),
            "isolated_utt_frac": float(np.mean(utt_unw == 0)) if self.n_utt > 0 else 0.0,
            "utt_deg_unw_median": float(np.median(utt_unw)) if self.n_utt > 0 else 0.0,
            "utt_deg_w_median_pos": float(np.median(pos_utt)) if len(pos_utt) > 0 else 0.0,
            "ent_deg_w_median_pos": float(np.median(pos_ent)) if len(pos_ent) > 0 else 0.0,
            "global_deg_w_median_pos": float(np.median(pos_all)) if len(pos_all) > 0 else 0.0,
            "ent_deg_w_max": float(np.max(ent_w)) if self.n_ent > 0 else 0.0,
            "corr_utt_unw_vs_weighted_deg": corr_utt,
        }


def build_bipartite_graph_from_matrix(
    sample_id: str,
    entities: tuple[str, ...],
    B: sparse.csr_matrix,
    *,
    weight_mode: str = "tf",
) -> BipartiteMemoryGraph:
    """Construct validated BipartiteMemoryGraph from biadjacency matrix B (n_utt x n_ent)."""
    B_csr = B.tocsr().astype(np.float64)
    B_csr.eliminate_zeros()
    if B_csr.nnz > 0 and float(B_csr.data.min()) < 0.0:
        raise ValueError("Bipartite biadjacency matrix B contains negative weights.")

    n_utt, n_ent = B_csr.shape
    z_uu = sparse.csr_matrix((n_utt, n_utt), dtype=np.float64)
    z_ee = sparse.csr_matrix((n_ent, n_ent), dtype=np.float64)
    W = sparse.bmat([[z_uu, B_csr], [B_csr.T, z_ee]], format="csr", dtype=np.float64)
    W.eliminate_zeros()

    deg_w = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)
    deg_unw = np.diff(W.indptr).astype(np.int64)

    inv_d = np.where(deg_w > 0.0, 1.0 / np.maximum(deg_w, 1e-30), 0.0)
    P = (sparse.diags(inv_d) @ W).tocsr()
    P_T = P.T.tocsr()

    return BipartiteMemoryGraph(
        sample_id=sample_id,
        weight_mode=weight_mode,
        n_utt=n_utt,
        n_ent=n_ent,
        entities=entities,
        entity_to_local_idx={e: i for i, e in enumerate(entities)},
        B=B_csr,
        W=W,
        deg_unw=deg_unw,
        deg_w=deg_w,
        P=P,
        P_T=P_T,
    )


def build_bipartite_graph(
    sample_id: str,
    utterance_mentions: list[list[str]],
    *,
    weight_mode: str = "tf",
) -> BipartiteMemoryGraph:
    """Build strict Entity-Utterance bipartite graph from per-utterance mentions.

    Physically receives ONLY per-utterance entity mention lists (zero QA/label info).
    """
    if weight_mode not in ("tf", "binary"):
        raise ValueError(f"Unsupported weight_mode: {weight_mode}")

    n_utt = len(utterance_mentions)
    ent_vocab = sorted({e for mentions in utterance_mentions for e in mentions})
    ent_to_idx = {e: i for i, e in enumerate(ent_vocab)}
    n_ent = len(ent_vocab)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for u_idx, mentions in enumerate(utterance_mentions):
        if not mentions:
            continue
        counts = Counter(mentions)
        for ent, cnt in counts.items():
            rows.append(u_idx)
            cols.append(ent_to_idx[ent])
            vals.append(float(cnt) if weight_mode == "tf" else 1.0)

    B = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float64), (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(n_utt, n_ent),
        dtype=np.float64,
    )
    return build_bipartite_graph_from_matrix(
        sample_id=sample_id,
        entities=tuple(ent_vocab),
        B=B,
        weight_mode=weight_mode,
    )


def assert_strict_bipartite_invariants(graph: BipartiteMemoryGraph) -> None:
    """Hard assertion check that G is strictly bipartite, symmetric, and non-negative."""
    nu = graph.n_utt
    W = graph.W
    if W[:nu, :nu].nnz != 0:
        raise AssertionError(f"Bipartite violation: {W[:nu, :nu].nnz} utterance-utterance edges!")
    if W[nu:, nu:].nnz != 0:
        raise AssertionError(f"Bipartite violation: {W[nu:, nu:].nnz} entity-entity edges!")
    diff = W - W.T
    if diff.nnz != 0 and float(np.max(np.abs(diff.data))) > 1e-12:
        raise AssertionError("Symmetry violation in W!")
    if W.nnz > 0 and float(W.data.min()) < 0.0:
        raise AssertionError("Negative weight violation in W!")
