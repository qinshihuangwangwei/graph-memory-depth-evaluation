"""B01 skeleton v0.2: multi-pair, multi-condition controlled generator.

Scope:
  - DEV seeds 0-999 only; confirmation seeds 10000-10999 are rejected.
  - conditions: MATCHED (TMS), GIN (graph-isomorphic), LABEL_PERMUTED (LPC);
  - multiple disjoint matched pairs per stream, each with its own probe time;
  - per-pair frequency/distance/degree/weight/path balance checks;
  - stream-level accept/reject retry loop; failed attempts are recorded, never
    silently accepted;
  - no file writes, no confirmation run, no H2 verdict.

The generator is deliberately small. It is not a full semantic/realistic stream
generator and does not claim that TMS differences establish semantic relevance.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from ivrc.config import MechConfig
from ivrc.generator import Probe, Stream
from ivrc.mechanism import activity_trace, build_graph, last_occurrence

DEV_SEED_MAX = 999
CONDITIONS = ("MATCHED", "GIN", "LABEL_PERMUTED", "POSITIVE_CONTROL")
CONDITION_ARM = {"MATCHED": "TMS", "GIN": "GIN",
                 "LABEL_PERMUTED": "LPC", "POSITIVE_CONTROL": "TMS"}
ARMS = ("TMS", "GIN", "LPC")
FAULT_MODES = ("none", "distance", "degree", "weight", "not_far")


class GenerationError(ValueError):
    """No acceptable pair set after the allowed attempts."""

    def __init__(self, message: str, rejected: list[dict], attempts: int):
        super().__init__(message)
        self.rejected = rejected
        self.attempts = attempts


@dataclass(frozen=True)
class ControlledPair:
    matched_group: str
    arm: str
    target: int
    decoy: int
    cue: int
    filler: int
    probe_t: int
    target_position: int
    decoy_position: int


@dataclass
class ControlledStream:
    stream: Stream
    pairs: list[ControlledPair]
    matchings: list[dict]
    rejected: list[dict]
    attempts: int
    arm: str
    condition: str
    seed: int
    positive_control: bool = False
    metadata: dict = field(default_factory=dict)

    @property
    def pair(self) -> ControlledPair:
        if not self.pairs:
            raise IndexError("no matched pairs in this stream")
        return self.pairs[0]

    @property
    def matching(self) -> dict:
        if not self.matchings:
            raise IndexError("no matching report in this stream")
        return self.matchings[0]

    def as_raw(self) -> dict:
        return {
            "schema_version": "dev-stream-v1",
            "condition": f"B01_{self.condition}",
            "items": self.stream.items.tolist(),
            "positions_before_overwrites": [],
            "occurrences_after_overwrites": {str(k): v for k, v in self.stream.occurrences.items()},
            "truth_edges": [list(e) for e in self.stream.truth_edges],
            "bridged": [list(e) for e in self.stream.bridged],
            "decoys": [list(e) for e in self.stream.decoys],
            "vocab": {str(k): v for k, v in self.stream.vocab.items()},
            "truth_probes": [asdict(p) for p in self.stream.probes],
            "decoy_probes": [asdict(p) for p in self.stream.decoy_probes],
            "meta": {"seed": self.seed, "arm": self.arm,
                     "condition": self.condition,
                     "positive_control": self.positive_control,
                     "pc_fraction": self.metadata.get("pc_fraction"),
                     "pc_applied": self.metadata.get("pc_applied"),
                     "n_events": int(self.stream.meta.get("n_events", 0)),
                     "pairs": [asdict(p) for p in self.pairs],
                     "matchings": self.matchings,
                     "attempts": self.attempts,
                     "rejected": self.rejected},
        }


def _degree(graph, tok: int) -> int:
    return len(graph.adj.get(tok, {}))


def _weight(graph, tok: int) -> float:
    return float(sum(graph.adj.get(tok, {}).values()))


def _path_from_trace(graph, trace, tok: int) -> int | None:
    if tok in trace:
        return 0
    seen = set(trace)
    frontier = list(sorted(trace))
    dist = {u: 0 for u in frontier}
    while frontier:
        nxt = []
        for u in frontier:
            for v in sorted(graph.adj.get(u, {})):
                if v in seen or graph.adj[u][v] <= 0:
                    continue
                seen.add(v)
                dist[v] = dist[u] + 1
                if v == tok:
                    return dist[v]
                nxt.append(v)
        frontier = nxt
    return None


def _matching_report(stream: Stream, pair: ControlledPair, cfg: MechConfig,
                     distance_tol: int = 2) -> dict:
    t = pair.probe_t
    prefix = stream.items[:t]
    graph = build_graph(prefix, cfg.window, cfg.gamma)
    trace = activity_trace(prefix, t, cfg.h, cfg.beta)
    last = last_occurrence(prefix, t)
    rows = {}
    for label, tok in (("target", pair.target), ("decoy", pair.decoy)):
        rows[label] = {
            "frequency": int(np.sum(stream.items == tok)),
            "distance": int(t - last[tok]) if tok in last else None,
            "degree": _degree(graph, tok),
            "weight": _weight(graph, tok),
            "path": _path_from_trace(graph, trace, tok),
            "in_pool": (tok in last and tok not in trace
                        and t - 1 - last[tok] >= cfg.h_ref),
        }
    a, b = rows["target"], rows["decoy"]
    far_frac = 0.7
    checks = {
        "frequency_equal": a["frequency"] == b["frequency"],
        "distance_within_tol": (a["distance"] is not None and b["distance"] is not None
                                and abs(a["distance"] - b["distance"]) <= distance_tol),
        "both_far": (a["distance"] is not None and b["distance"] is not None
                     and a["distance"] > far_frac * stream.T
                     and b["distance"] > far_frac * stream.T),
        "degree_equal": a["degree"] == b["degree"],
        "degree_within_tol": abs(a["degree"] - b["degree"]) <= 1,
        "weight_close": (abs(a["weight"] - b["weight"]) <= 1e-9
                         if max(a["weight"], b["weight"]) == 0
                         else abs(a["weight"] - b["weight"]) / max(a["weight"], b["weight"]) <= 0.01),
        "path_equal": a["path"] == b["path"],
        "both_in_pool": a["in_pool"] and b["in_pool"],
    }
    required = {k: v for k, v in checks.items() if k != "degree_equal"}
    return {"arm": pair.arm, "matched_group": pair.matched_group,
            "target": a, "decoy": b, "checks": checks,
            "passed": all(required.values())}


def _candidate(seed: int, arm: str, n_pairs: int, T: int, n_events: int,
               attempt: int, fault_mode: str = "none",
               condition: str = "MATCHED",
               positive_control_apply: bool = True) -> tuple[Stream, list[ControlledPair]]:
    rng = np.random.default_rng([seed, attempt])
    needed = 4 * n_pairs
    if needed > n_events - 1:
        raise ValueError(f"n_events={n_events} too small for {n_pairs} pairs (need {needed} ids)")
    ids = rng.choice(np.arange(1, n_events), size=needed, replace=False).tolist()
    items = np.zeros(T, dtype=np.int64)
    pairs: list[ControlledPair] = []
    slots = []
    if n_pairs > 3:
        raise ValueError("this T=200 skeleton supports at most 3 pairs")
    for i in range(n_pairs):
        target, decoy, cue, filler = (int(x) for x in ids[4 * i:4 * i + 4])
        probe_t = T - 1 - 12 * i
        # Place the pair early so the strict >0.7T far condition holds at the
        # late probe. Distance target/decoy differs by 2 (within B01 tolerance).
        # Jitter gives the accept/reject loop different placements per attempt.
        jitter = int(rng.integers(0, 4))
        target_pos = probe_t - 150 - 8 * i + jitter
        decoy_pos = target_pos - 2
        if decoy_pos - 1 < 0 or target_pos + 1 >= probe_t:
            raise ValueError("T too small for requested pairs")
        slot = set(range(decoy_pos - 1, target_pos + 2))
        if slot & set(slots):
            raise ValueError("pair slots overlap")
        slots.extend(sorted(slot))
        items[target_pos] = target
        items[target_pos + 1] = cue
        items[decoy_pos - 1] = filler if arm != "GIN" else cue
        items[decoy_pos] = decoy
        pairs.append(ControlledPair(
            matched_group=f"b01_{seed}_{arm}_{i}",
            arm=arm, target=target, decoy=decoy, cue=cue, filler=filler,
            probe_t=probe_t, target_position=target_pos, decoy_position=decoy_pos,
        ))
    # Deliberate matching faults for detector validation. They are applied to
    # every attempt; the retry loop must still refuse to return a compromised
    # stream, so callers see GenerationError with the failed checks.
    if fault_mode in {"distance", "not_far"}:
        updated = []
        for pair in pairs:
            items[pair.target_position] = 0
            items[pair.decoy_position] = 0
            if fault_mode == "distance":
                new_target = pair.target_position
                new_decoy = pair.target_position + 4
            else:
                new_target = pair.probe_t - 10
                new_decoy = pair.probe_t - 12
            if not (0 <= new_decoy < T and 0 <= new_target < T):
                raise ValueError("fault placement outside stream")
            items[new_target] = pair.target
            items[new_decoy] = pair.decoy
            updated.append(replace(pair, target_position=new_target,
                                   decoy_position=new_decoy))
        pairs = updated
    elif fault_mode == "degree":
        extras = [x for x in range(1, n_events) if x not in ids][:2]
        if len(extras) < 2:
            raise ValueError("no unused ids for degree fault")
        for pair in pairs:
            items[pair.target_position + 4] = extras[0]
            items[pair.target_position + 5] = extras[1]
    elif fault_mode == "weight":
        # Move the pair to the stream boundary so the shorter in-window prefix
        # changes the incident total weight without changing label frequency.
        if len(pairs) != 1:
            raise ValueError("weight fault supports one pair")
        pair = pairs[0]
        items[pair.target_position] = 0
        items[pair.decoy_position] = 0
        items[1] = pair.target
        items[3] = pair.decoy
        items[0] = pair.filler
        items[5] = pair.cue
        pairs = [replace(pair, target_position=1, decoy_position=3)]
    elif fault_mode != "none":
        raise ValueError(f"unknown fault_mode {fault_mode!r}")
    if condition == "POSITIVE_CONTROL" and positive_control_apply:
        if fault_mode != "none":
            raise ValueError("positive control cannot be combined with fault injection")
        if len(pairs) != 1:
            raise ValueError("positive control supports one pair")
        pair = pairs[0]
        # Preset, auditable target advantage for assay sensitivity only:
        # keep the target as constructed and move the decoy into an isolated
        # block whose whole ±window is filled with unique, trace-disconnected
        # tokens. This deliberately breaks matching; it is not H2 data.
        new_decoy = pair.target_position - 12
        if new_decoy - 5 <= 0 or new_decoy + 5 >= pair.target_position:
            raise ValueError("positive-control block does not fit")
        items[pair.decoy_position] = 0
        used = set(ids) | {0, pair.target, pair.decoy, pair.cue, pair.filler}
        extras = [x for x in range(1, n_events) if x not in used]
        if len(extras) < 10:
            raise ValueError("not enough unused ids for positive-control block")
        for offset in range(-5, 6):
            items[new_decoy + offset] = extras[(offset + 5) % len(extras)]
        items[new_decoy] = pair.decoy
        pairs = [replace(pair, decoy_position=new_decoy)]
    occ: dict[int, list[int]] = {}
    for pos, tok in enumerate(items):
        occ.setdefault(int(tok), []).append(pos)
    probes, decoy_probes = [], []
    truth_edges, decoy_edges = [], []
    for pair in pairs:
        probes.append(Probe(t=pair.probe_t, future_event=int(items[pair.probe_t]),
                            targets=[pair.target],
                            distances={pair.target: pair.probe_t - occ[pair.target][-1]}))
        decoy_probes.append(Probe(t=pair.probe_t, future_event=int(items[pair.probe_t]),
                                  targets=[pair.decoy],
                                  distances={pair.decoy: pair.probe_t - occ[pair.decoy][-1]},
                                  decoy=True))
        truth_edges.append((pair.cue, pair.target))
        decoy_edges.append((pair.cue if arm == "GIN" else pair.filler, pair.decoy))
    stream = Stream(
        condition=f"B01_{arm}", items=items, pos=[], occurrences=occ,
        truth_edges=truth_edges, bridged=[], decoys=decoy_edges,
        vocab={int(tok): f"event{tok}" for tok in set(items)},
        probes=probes, decoy_probes=decoy_probes,
        meta={"seed": seed, "arm": arm, "condition": arm,
              "n_events": n_events, "generator_version": "B01-skeleton-v0.2",
              "n_pairs": n_pairs},
    )
    return stream, pairs


def generate_controlled(seed: int, arm: str = "TMS", *, T: int = 200,
                        n_events: int = 20, n_pairs: int = 1,
                        condition: str | None = None, max_attempts: int = 8,
                        strict: bool = True, fault_mode: str = "none",
                        pc_fraction: float = 1.0) -> ControlledStream:
    """Generate a DEV controlled stream with one or more matched pairs."""
    if not isinstance(seed, int) or not 0 <= seed <= DEV_SEED_MAX:
        raise ValueError("B01 accepts only DEV seeds 0-999; 10000-10999 are forbidden")
    if condition is None:
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        condition = {"TMS": "MATCHED", "GIN": "GIN", "LPC": "LABEL_PERMUTED"}[arm]
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    expected_arm = CONDITION_ARM[condition]
    if arm != expected_arm:
        raise ValueError(f"condition {condition} requires arm {expected_arm}")
    if n_pairs < 1 or n_pairs > 3:
        raise ValueError("n_pairs must be in 1..3 for this T=200 skeleton")
    if condition == "POSITIVE_CONTROL" and n_pairs != 1:
        raise ValueError("POSITIVE_CONTROL supports exactly one pair")
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    if fault_mode not in FAULT_MODES:
        raise ValueError(f"fault_mode must be one of {FAULT_MODES}")
    if not 0 < pc_fraction <= 1:
        raise ValueError("pc_fraction must be in (0,1]")
    if condition == "POSITIVE_CONTROL" and fault_mode != "none":
        raise ValueError("positive control cannot be combined with fault injection")
    pc_units = int(round(pc_fraction * 100))
    pc_apply = condition == "POSITIVE_CONTROL" and (seed % 100) < pc_units
    if T < 12 * n_pairs + 20:
        raise ValueError("T too small for requested n_pairs")

    rejected = []
    last_error = None
    for attempt in range(max_attempts):
        try:
            stream, pairs = _candidate(seed, arm, n_pairs, T, n_events, attempt,
                                       fault_mode=fault_mode, condition=condition,
                                       positive_control_apply=pc_apply)
            cfg = MechConfig(window=5, h=5, h_ref=5, k=5)
            matchings = [_matching_report(stream, p, cfg) for p in pairs]
            if condition == "POSITIVE_CONTROL" and pc_apply:
                return ControlledStream(
                    stream=stream, pairs=pairs, matchings=matchings,
                    rejected=rejected, attempts=attempt + 1,
                    arm=arm, condition=condition, seed=seed,
                    positive_control=True,
                    metadata={"dev_only": True, "confirmation_seed_forbidden": True,
                              "positive_control": True, "pc_fraction": pc_fraction,
                              "pc_applied": True,
                              "purpose": "assay sensitivity, not H2"},
                )
            failed = [m for m in matchings if not m["passed"]]
            if not failed:
                if condition == "LABEL_PERMUTED":
                    # Swap the external labels; items/graph stay unchanged.
                    stream.probes, stream.decoy_probes = stream.decoy_probes, stream.probes
                    for p in stream.probes:
                        p.decoy = False
                    for p in stream.decoy_probes:
                        p.decoy = True
                return ControlledStream(
                    stream=stream, pairs=pairs, matchings=matchings,
                    rejected=rejected, attempts=attempt + 1,
                    arm=arm, condition=condition, seed=seed,
                    positive_control=(condition == "POSITIVE_CONTROL"),
                    metadata={"dev_only": True, "confirmation_seed_forbidden": True,
                              "pc_fraction": pc_fraction, "pc_applied": False,
                              "accept_reject": {"attempts": attempt + 1,
                                                "rejected": len(rejected)}},
                )
            rejected.append({"attempt": attempt + 1,
                             "failed_groups": [m["matched_group"] for m in failed],
                             "failed_checks": [m["checks"] for m in failed]})
        except ValueError as exc:
            last_error = exc
            rejected.append({"attempt": attempt + 1, "error": str(exc)})
    message = (f"no pair set passed after {max_attempts} attempts: "
               f"last={last_error}; rejected={rejected}")
    raise GenerationError(message, rejected=rejected, attempts=max_attempts)
