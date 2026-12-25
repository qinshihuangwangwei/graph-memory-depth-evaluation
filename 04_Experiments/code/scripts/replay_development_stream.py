#!/usr/bin/env python
"""Replay one saved DEV stream through the current evaluation protocol.

Reads an existing `dev-stream-v1` JSON (and optionally its saved evaluation),
validates schema/hash/stream structure, re-runs the evaluation without
regenerating the stream, and reports whether the replay matches the saved run.

Exit codes: 0 = replay/match or no comparison requested; 2 = saved/replay
mismatch; 1 = invalid input or error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

from ivrc_next.replay import replay_saved_stream  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, help="saved *_stream.json")
    ap.add_argument("--evaluation", default=None, help="saved *_evaluation.json")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args(argv)
    try:
        result = replay_saved_stream(args.raw, args.evaluation)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "error", "type": type(exc).__name__,
                          "message": str(exc)}, ensure_ascii=False))
        return 1
    summary = {
        "raw": str(args.raw),
        "evaluation": str(args.evaluation) if args.evaluation else None,
        "raw_sha256": result["raw_sha256"],
        "comparison": result["comparison"],
        "replay_status": result["replay"]["status"],
        "n_probes": result["replay"]["n_probes"],
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        summary["out"] = str(out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if result["comparison"].get("status") == "mismatch" else 0


if __name__ == "__main__":
    raise SystemExit(main())
