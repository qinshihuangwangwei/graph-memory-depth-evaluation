"""Replay saved DEV streams through the current evaluation protocol.

A03 addition. Strict loader (schema/hash/stream validation) + optional
comparison against the saved evaluation. It never regenerates a stream.
"""
from __future__ import annotations

import json
from pathlib import Path

from ivrc.config import MechConfig

from .evaluation import Protocol, run_stream
from .validation import load_dev_stream, sha256_file

COMPARE_KEYS = ("n_probes", "status", "failure_counts", "empty_counts", "probes")
RTOL = 1e-9
ATOL = 1e-12


def _tolerant_equal(a, b) -> bool:
    """Structural equality; floats within a fixed numerical tolerance.

    Replays on a different BLAS/NumPy build can differ in the last bits of a
    linear solve; token order, counts and statuses must still match exactly.
    """
    import numpy as np

    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_tolerant_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_tolerant_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        if isinstance(a, float) or isinstance(b, float):
            return bool(np.isclose(a, b, rtol=RTOL, atol=ATOL))
        return a == b
    return a == b


def protocol_from_saved(saved: dict) -> Protocol:
    cfg = saved.get("config")
    if not isinstance(cfg, dict):
        raise ValueError("saved evaluation has no config object")
    mech = cfg.get("mech")
    if not isinstance(mech, dict):
        raise ValueError("saved evaluation has no mech config")
    return Protocol(
        mech=MechConfig(**mech),
        far_frac=float(cfg.get("far_frac", 0.7)),
        ppr_alpha=float(cfg.get("ppr_alpha", 0.85)),
        svd_dim=int(cfg.get("svd_dim", 30)),
    )


def _compare_probes(saved: list, replay: list) -> tuple[bool, dict[str, list[int]]]:
    """Compare probes structurally; separate known backend-sensitive SVD output."""
    if len(saved) != len(replay):
        return False, {}
    env: dict[str, list[int]] = {}
    for i, (a, b) in enumerate(zip(saved, replay)):
        pa = {**a, "methods": {m: v for m, v in a["methods"].items()
                               if m != "ppmi_svd"}}
        pb = {**b, "methods": {m: v for m, v in b["methods"].items()
                               if m != "ppmi_svd"}}
        if not _tolerant_equal(pa, pb):
            return False, {}
        for field in ("status", "topk", "ranking_positive", "metrics"):
            if not _tolerant_equal(a["methods"]["ppmi_svd"][field],
                                   b["methods"]["ppmi_svd"][field]):
                env.setdefault("ppmi_svd", []).append(i)
                break
    return True, env


def replay_saved_stream(raw_path: str | Path,
                        evaluation_path: str | Path | None = None) -> dict:
    raw_path = Path(raw_path)
    saved = None
    expected_hash = None
    if evaluation_path is not None:
        saved = json.loads(Path(evaluation_path).read_text(encoding="utf-8"))
        expected_hash = saved.get("raw_stream_sha256")
    stream = load_dev_stream(raw_path, expected_sha256=expected_hash)
    protocol = protocol_from_saved(saved) if saved is not None else Protocol()
    seed = int(stream.meta.get("seed", 0))
    replay = run_stream(stream, protocol, seed)
    replay["raw_stream_sha256"] = sha256_file(raw_path)

    comparison = {"status": "not_requested"}
    if saved is not None:
        mismatches = []
        env_sensitive: dict[str, list[int]] = {}
        for key in COMPARE_KEYS:
            if key == "probes":
                same, env_sensitive = _compare_probes(saved.get(key, []), replay.get(key, []))
            else:
                same = replay.get(key) == saved.get(key)
            if not same:
                mismatches.append(key)
        if mismatches:
            status = "mismatch"
        elif env_sensitive:
            status = "match_with_environment_sensitive_methods"
        else:
            status = "match"
        comparison = {
            "status": status,
            "mismatched_keys": mismatches,
            "protocol_match": replay.get("config") == saved.get("config"),
            "float_tolerance": {"rtol": RTOL, "atol": ATOL},
            "environment_sensitive_methods": {
                method: {"probe_indices": indices}
                for method, indices in env_sensitive.items()
            },
            "environment_note": (
                "PPMI+SVD decompositions can differ across BLAS/NumPy builds; "
                "these differences are reported separately and are not treated "
                "as a structural replay failure."
            ) if env_sensitive else None,
        }
    return {"raw_sha256": replay["raw_stream_sha256"],
            "replay": replay, "comparison": comparison}
