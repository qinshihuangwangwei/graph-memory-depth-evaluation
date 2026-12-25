"""Structural validation and replay for saved DEV streams.

A03 additions, independent of the frozen `ivrc` implementation. Nothing here
regenerates confirmation streams or assigns scientific verdicts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ivrc.generator import Probe, Stream

SCHEMA = "dev-stream-v1"


def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _int_list(values, name: str) -> list[int]:
    if not isinstance(values, list) or not all(_is_int(v) for v in values):
        raise ValueError(f"{name} must be a list of integers")
    return [int(v) for v in values]


def validate_stream(stream: Stream) -> None:
    """Fail loudly on malformed DEV streams before any method is scored."""
    if not isinstance(stream.condition, str) or not stream.condition.strip():
        raise ValueError("stream.condition must be a non-empty string")
    items = np.asarray(stream.items)
    if items.ndim != 1 or len(items) < 2:
        raise ValueError("items must be a 1-D array with at least two entries")
    if not np.issubdtype(items.dtype, np.integer):
        raise ValueError("items must have an integer dtype")
    if (items < 0).any():
        raise ValueError("items must be non-negative integer token ids")
    T = int(len(items))
    if len(stream.occurrences) == 0:
        raise ValueError("occurrences must not be empty")
    expected_occ: dict[int, list[int]] = {}
    for pos, tok in enumerate(items):
        expected_occ.setdefault(int(tok), []).append(pos)
    actual_occ: dict[int, list[int]] = {}
    for tok, positions in stream.occurrences.items():
        if not _is_int(tok) or int(tok) < 0:
            raise ValueError("occurrence keys must be non-negative integers")
        actual_occ[int(tok)] = _int_list(positions, f"occurrences[{tok}]")
    if actual_occ != expected_occ:
        raise ValueError("occurrences do not match the item sequence")
    for tok in actual_occ:
        positions = actual_occ[tok]
        if positions != sorted(positions) or any(p < 0 or p >= T for p in positions):
            raise ValueError(f"occurrence positions for {tok} are out of range or unsorted")
    if stream.pos:
        pos_list = _int_list(stream.pos, "pos")
        n_events = stream.meta.get("n_events") if isinstance(stream.meta, dict) else None
        if not _is_int(n_events) or n_events < 1:
            raise ValueError("non-empty pos requires meta['n_events']")
        if len(pos_list) != int(n_events):
            raise ValueError("pos must contain one entry per event id")
        if any(p < 0 or p >= T for p in pos_list):
            raise ValueError("pos entries must be in-range positions")
        # Saved DEV streams store positions *before* bridge overwrites, so they
        # are intentionally not compared with the final item sequence.
    for name, edges in (("truth_edges", stream.truth_edges),
                        ("bridged", stream.bridged), ("decoys", stream.decoys)):
        if not isinstance(edges, list):
            raise ValueError(f"{name} must be a list")
        for edge in edges:
            if not isinstance(edge, (tuple, list)) or len(edge) != 2 or not all(_is_int(x) for x in edge):
                raise ValueError(f"{name} entries must be pairs of integers")
            if int(edge[0]) not in actual_occ or int(edge[1]) not in actual_occ:
                raise ValueError(f"{name} references an event absent from the stream")
    if not isinstance(stream.vocab, dict):
        raise ValueError("vocab must be a dict")
    for tok, label in stream.vocab.items():
        if not _is_int(tok) or not isinstance(label, str):
            raise ValueError("vocab keys must be integer token ids and values strings")
    validate_probes(stream.probes, T, actual_occ, items, decoy=False, name="probes")
    validate_probes(stream.decoy_probes, T, actual_occ, items, decoy=True, name="decoy_probes")
    if not stream.probes:
        raise ValueError("stream must contain at least one truth probe")
    # Truth and decoy labels at the same probe time must not overlap.
    by_t = {p.t: set(p.targets) for p in stream.probes}
    for p in stream.decoy_probes:
        if p.t in by_t and by_t[p.t] & set(p.targets):
            raise ValueError(f"target and decoy labels overlap at probe t={p.t}")


def validate_probes(probes, T: int, occurrences: dict[int, list[int]], items,
                    *, decoy: bool, name: str) -> None:
    if not isinstance(probes, list):
        raise ValueError(f"{name} must be a list")
    seen_times: set[int] = set()
    for p in probes:
        if not isinstance(p, Probe):
            raise ValueError(f"{name} entries must be Probe objects")
        if not _is_int(p.t) or not 0 < int(p.t) < T:
            raise ValueError(f"{name} probe t must satisfy 0 < t < {T}")
        t = int(p.t)
        # Saved decoy probes can share a future-event position for different
        # decoy pairs; their labels are unioned at evaluation time. Truth
        # probes, by contrast, must be one per probe position.
        if t in seen_times and not decoy:
            raise ValueError(f"duplicate {name} probe time t={t}")
        seen_times.add(t)
        if not _is_int(p.future_event) or int(p.future_event) != int(items[t]):
            raise ValueError(f"{name}[t={t}] future_event does not match items[t]")
        targets = _int_list(p.targets, f"{name}[t={t}].targets")
        if not targets:
            raise ValueError(f"{name}[t={t}] has no targets")
        if len(set(targets)) != len(targets):
            raise ValueError(f"{name}[t={t}] has duplicate targets")
        for tok in targets:
            if tok not in occurrences:
                raise ValueError(f"{name}[t={t}] target {tok} is absent from the stream")
            if not any(pos < t for pos in occurrences[tok]):
                raise ValueError(f"{name}[t={t}] target {tok} has no occurrence in the prefix")
        if not isinstance(p.distances, dict):
            raise ValueError(f"{name}[t={t}] distances must be a dict")
        for tok, dist in p.distances.items():
            if not _is_int(tok) or not _is_int(dist) or int(tok) not in targets or int(dist) < 0:
                raise ValueError(f"{name}[t={t}] invalid distance entry")
        if bool(p.decoy) != bool(decoy):
            raise ValueError(f"{name}[t={t}] decoy flag mismatch")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dev_stream(path: str | Path, expected_sha256: str | None = None) -> Stream:
    """Load a saved `dev-stream-v1` JSON file with schema and hash checks."""
    p = Path(path)
    digest = sha256_file(p)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"raw stream hash mismatch: {digest} != {expected_sha256}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA:
        raise ValueError(f"expected schema_version={SCHEMA!r}")
    for key in ("condition", "items", "occurrences_after_overwrites", "truth_edges",
                "bridged", "decoys", "vocab", "truth_probes", "decoy_probes"):
        if key not in data:
            raise ValueError(f"missing raw-stream field: {key}")
    items = np.array(_int_list(data["items"], "items"), dtype=np.int64)
    occurrences = {int(k): _int_list(v, f"occurrences[{k}]")
                   for k, v in data["occurrences_after_overwrites"].items()}
    vocab = {int(k): str(v) for k, v in data["vocab"].items()}
    probes = [_probe_from_dict(p, False) for p in data["truth_probes"]]
    decoy_probes = [_probe_from_dict(p, True) for p in data["decoy_probes"]]
    stream = Stream(
        condition=str(data["condition"]),
        items=items,
        pos=_int_list(data.get("positions_before_overwrites", []), "pos"),
        occurrences=occurrences,
        truth_edges=[tuple(int(x) for x in e) for e in data["truth_edges"]],
        bridged=[tuple(int(x) for x in e) for e in data["bridged"]],
        decoys=[tuple(int(x) for x in e) for e in data["decoys"]],
        vocab=vocab,
        probes=probes,
        decoy_probes=decoy_probes,
        meta=dict(data.get("meta") or {}),
    )
    validate_stream(stream)
    return stream


def _probe_from_dict(row: dict, decoy: bool) -> Probe:
    if not isinstance(row, dict):
        raise ValueError("probe entries must be objects")
    for key in ("t", "future_event", "targets", "distances"):
        if key not in row:
            raise ValueError(f"probe missing field: {key}")
    return Probe(
        t=int(row["t"]),
        future_event=int(row["future_event"]),
        targets=_int_list(row["targets"], "probe targets"),
        distances={int(k): int(v) for k, v in row["distances"].items()},
        decoy=decoy,
    )
