"""Dense event-stream generator (three-layer design, manuscript Section 5.2).

Differences from the sparse positional version (v0.1): the stream is a dense
sequence of event occurrences (episodes of repeated events) instead of events
placed in a mostly-filler stream.  This matches the manuscript's T=1000 "items
per stream" and keeps the activity trace informative.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import GenConfig, condition_overrides

EVENT_BASE = 0
BRIDGE_BASE = 1_000
FILLER_BASE = 9_000_000


@dataclass
class Probe:
    t: int                          # observed prefix length; the future event is items[t]
    future_event: int
    targets: list[int]              # relevant past events
    distances: dict[int, int]       # target -> temporal distance of the last occurrence
    decoy: bool = False


@dataclass
class Stream:
    condition: str
    items: np.ndarray               # int token ids, shape (T,)
    pos: list[int]                  # event id -> first occurrence position
    occurrences: dict[int, list[int]]
    truth_edges: list[tuple[int, int]]     # (a, b), a is temporally earlier
    bridged: list[tuple[int, int]]
    decoys: list[tuple[int, int]]
    vocab: dict[int, str]
    probes: list[Probe]
    decoy_probes: list[Probe]
    meta: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return int(len(self.items))

    def prefix(self, t: int) -> np.ndarray:
        return self.items[:t]


def _occurrences(items: np.ndarray) -> dict[int, list[int]]:
    occ: dict[int, list[int]] = {}
    for p, tok in enumerate(items):
        occ.setdefault(int(tok), []).append(p)
    return occ


def _slots_near(items: np.ndarray, occ: dict[int, list[int]], token: int, w: int,
                k: int, used: set[int], forbidden: set[int] | None = None
                ) -> list[int]:
    """Candidate overwrite positions within w of an occurrence of `token`.

    Positions are never chosen if they hold `forbidden` tokens or a token whose
    last occurrence would be destroyed by the overwrite.
    """
    forbidden = forbidden or set()
    cand: list[int] = []
    for p in occ.get(token, []):
        for q in range(max(1, p - w), min(len(items) - 1, p + w) + 1):
            if q == p or q in used:
                continue
            tok_q = int(items[q])
            if tok_q == token or tok_q in forbidden:
                continue
            if len(occ.get(tok_q, [])) <= 1:
                continue
            if q not in cand:
                cand.append(q)
    cand.sort(key=lambda q: abs(q - min(occ[token], key=lambda p: abs(p - q))))
    return cand[:k]


def _insert_bridge(items: np.ndarray, occ: dict[int, list[int]], a: int, b: int,
                   w: int, next_bridge: int, used: set[int]
                   ) -> tuple[bool, str, int, list[int]]:
    """Insert bridge events B1,B2 (path length 3) or a shared B (path length 2).

    Preferred: B1 at a free position near a; B2 at another position near a and
    at one near b -> a-B1-B2-b (3 edges).
    Fallback: one B occurring near a and near b -> a-B-b (2 edges).
    """
    used = set(used)
    sa = _slots_near(items, occ, a, w, 3, used, forbidden={a, b})
    sb = _slots_near(items, occ, b, w, 1, used, forbidden={a, b})

    def _token(q: int) -> int:
        return int(items[q])

    def _valid(slots: list[int]) -> bool:
        if len(set(slots)) != len(slots):
            return False
        # overwriting two occurrences of the same token could erase it entirely
        return len({_token(q) for q in slots}) == len(slots)

    if len(sa) >= 2 and sb:
        for i in range(len(sa)):
            for j in range(i + 1, len(sa)):
                slots = [sa[i], sa[j], sb[0]]
                if _valid(slots):
                    b1, b2 = next_bridge, next_bridge + 1
                    items[slots[0]] = b1
                    items[slots[1]] = b2
                    items[slots[2]] = b2
                    return True, "two_events", next_bridge + 2, slots
    for p in sa:
        for q in sb:
            slots = [p, q]
            if _valid(slots):
                bb = next_bridge
                items[slots[0]] = bb
                items[slots[1]] = bb
                return True, "shared_event", next_bridge + 1, slots
    return False, "failed", next_bridge, []


def _episode_groups(rng: np.random.Generator, n: int, n_ep: int) -> list[list[int]]:
    ev = list(range(n))
    rng.shuffle(ev)
    groups = [ev[i::n_ep] for i in range(n_ep)]
    return [g for g in groups if len(g) >= 2]


def make_stream(cfg: GenConfig, condition: str, seed: int) -> Stream:
    cfg = GenConfig(**{**cfg.describe(), **condition_overrides(condition)})
    rng = np.random.default_rng(seed)
    T, n, w = cfg.T, cfg.n_events, cfg.window

    n_ep = max(2, cfg.n_clusters)
    groups = _episode_groups(rng, n, n_ep)
    n_ep = len(groups)
    ep_len = T // n_ep
    T = ep_len * n_ep  # keep the stream divisible; overrides T by at most n_ep-1
    items = np.empty(T, dtype=np.int64)
    for ep, group in enumerate(groups):
        seq = rng.choice(group, size=ep_len, replace=True).astype(np.int64)
        seq[:len(group)] = np.array(group, dtype=np.int64)
        rng.shuffle(seq)
        items[ep * ep_len:(ep + 1) * ep_len] = seq

    occ = _occurrences(items)
    pos = [occ[e][0] for e in range(n)]
    ep_of = {e: ep for ep, g in enumerate(groups) for e in g}

    # ---------- truth edges: local (same episode, co-occurring) + far ----------
    local_pairs: list[tuple[int, int]] = []
    for g in groups:
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g[i], g[j]
                d = min(abs(pa - pb) for pa in occ[a][:5] for pb in occ[b][:5])
                if d <= w:
                    local_pairs.append((a, b) if pos[a] < pos[b] else (b, a))
    far_thresh = cfg.far_frac * T
    far_pairs: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = i, j
            if pos[a] > pos[b]:
                a, b = b, a
            if pos[b] - pos[a] > far_thresh:
                far_pairs.append((a, b))

    target_edges = max(1, int(round(cfg.mean_out_degree * n)))
    n_local = min(len(local_pairs), int(round(cfg.rho * target_edges)))
    n_far = min(len(far_pairs), target_edges - n_local)
    edges: list[tuple[int, int]] = []
    if n_local:
        for k in rng.choice(len(local_pairs), size=n_local, replace=False):
            edges.append(local_pairs[int(k)])
    if n_far:
        for k in rng.choice(len(far_pairs), size=n_far, replace=False):
            edges.append(far_pairs[int(k)])
    edges = list(dict.fromkeys(edges))

    # ---------- co-occurrence channel ----------
    bridges: list[tuple[int, int]] = []
    bridge_modes: dict[str, int] = {}
    used: set[int] = set()
    next_bridge = BRIDGE_BASE
    for a, b in edges:
        d = abs(pos[b] - pos[a])
        if d <= w:
            continue                      # local edge already co-occurs
        if rng.random() > cfg.kappa:
            continue                      # relevant but unreachable
        ok, mode, next_bridge, slots = _insert_bridge(items, occ, a, b, w,
                                                      next_bridge, used)
        if ok:
            bridges.append((a, b))
            bridge_modes[mode] = bridge_modes.get(mode, 0) + 1
            used.update(slots)
            occ = _occurrences(items)     # rebuild after overwrites

    # ---------- decoy channel ----------
    n_decoy = int(round(cfg.nu * len(bridges)))
    decoys: list[tuple[int, int]] = []
    if n_decoy > 0:
        edge_set = set(edges) | {(b, a) for a, b in edges}
        cands = [(a, b) for a in range(n) for b in range(n)
                 if pos[a] < pos[b] and pos[b] - pos[a] > 0.5 * T
                 and (a, b) not in edge_set and a in occ and b in occ]
        rng.shuffle(cands)
        for a, b in cands:
            if len(decoys) >= n_decoy:
                break
            ok, mode, next_bridge, slots = _insert_bridge(items, occ, a, b, w,
                                                          next_bridge, used)
            if ok:
                decoys.append((a, b))
                bridge_modes[mode] = bridge_modes.get(mode, 0) + 1
                used.update(slots)
                occ = _occurrences(items)

    # ---------- vocabulary ----------
    vocab: dict[int, str] = {e: f"event{e}" for e in range(n)}
    for tok in occ:
        if tok not in vocab:
            vocab[tok] = f"bridge{tok}"

    # ---------- probes ----------
    pre_by_event: dict[int, list[int]] = {}
    for a, b in edges:
        pre_by_event.setdefault(b, []).append(a)

    probes: list[Probe] = []
    for b, preds in sorted(pre_by_event.items()):
        # choose an occurrence of b that has at least one predecessor occurrence before it
        chosen = None
        for t in occ[b]:
            valid = []
            for a in preds:
                past = [p for p in occ[a] if p < t]
                if past:
                    valid.append((a, t - max(past)))
            if valid:
                chosen = Probe(t=t, future_event=b,
                               targets=sorted(a for a, _ in valid),
                               distances={a: d for a, d in valid})
                break
        if chosen is not None:
            probes.append(chosen)

    decoy_probes: list[Probe] = []
    for c, d in decoys:
        for t in occ[d]:
            past = [p for p in occ[c] if p < t]
            if past:
                decoy_probes.append(Probe(t=t, future_event=d, targets=[c],
                                          distances={c: t - max(past)}, decoy=True))
                break

    meta = {
        "condition": condition,
        "seed": seed,
        "T": T,
        "n_events": n,
        "n_episodes": n_ep,
        "episode_len": ep_len,
        "n_truth_edges": len(edges),
        "n_local_edges": sum(1 for a, b in edges if ep_of.get(a) == ep_of.get(b)),
        "n_bridges": len(bridges),
        "n_decoys": len(decoys),
        "bridge_modes": bridge_modes,
        "gen_config": cfg.describe(),
    }
    return Stream(condition=condition, items=items, pos=pos, occurrences=occ,
                  truth_edges=edges, bridged=bridges, decoys=decoys,
                  vocab=vocab, probes=probes, decoy_probes=decoy_probes, meta=meta)


def matching_report(s1: Stream, s2: Stream) -> dict:
    """Basic matching checks between two conditions (cf. Manuscript Section 5.2)."""
    def unigram(s: Stream) -> dict[int, float]:
        vals, counts = np.unique(s.items, return_counts=True)
        return {int(v): c / len(s.items) for v, c in zip(vals, counts)}

    def bigram(s: Stream) -> dict[tuple[int, int], float]:
        out: dict[tuple[int, int], float] = {}
        for a, b in zip(s.items[:-1], s.items[1:]):
            out[(int(a), int(b))] = out.get((int(a), int(b)), 0.0) + 1
        n = max(1, len(s.items) - 1)
        return {k: v / n for k, v in out.items()}

    def tv(p: dict, q: dict) -> float:
        keys = set(p) | set(q)
        return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)

    return {
        "unigram_tv": tv(unigram(s1), unigram(s2)),
        "bigram_tv": tv(bigram(s1), bigram(s2)),
        "len_diff": abs(s1.T - s2.T),
        "n_events_diff": abs(s1.meta["n_events"] - s2.meta["n_events"]),
        "n_bridges": (s1.meta["n_bridges"], s2.meta["n_bridges"]),
    }
