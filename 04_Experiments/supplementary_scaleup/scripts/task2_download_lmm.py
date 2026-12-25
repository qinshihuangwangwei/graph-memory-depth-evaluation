"""Resumable multi-worker Range downloader with exact SHA-256 verification for LongMemEval-M."""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True

EXPECTED_SIZE = 2737100077
EXPECTED_SHA256 = "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f"
URLS = [
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json",
    "https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json",
]
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB
MAX_WORKERS = 12


def sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest().lower()


def download_chunk(idx: int, start: int, end: int) -> tuple[int, int, bytes]:
    expected_len = end - start + 1
    last_err: Exception | None = None
    for attempt in range(10):
        url = URLS[attempt % len(URLS)]
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Range": f"bytes={start}-{end}",
                },
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status} for chunk {idx}")
                data = resp.read()
            if len(data) != expected_len:
                raise RuntimeError(
                    f"Short read on chunk {idx}: got {len(data)} vs {expected_len}"
                )
            return idx, start, data
        except Exception as exc:
            last_err = exc
            time.sleep(min(2.0 * (attempt + 1), 15.0))
    raise RuntimeError(f"Failed chunk {idx} ({start}-{end}): {last_err}")


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "_raw_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "longmemeval_m_cleaned.json"
    part_path = out_dir / "longmemeval_m_cleaned.json.part"
    meta_path = out_dir / "longmemeval_m_cleaned.json.meta.json"

    if final_path.exists():
        sz = final_path.stat().st_size
        if sz == EXPECTED_SIZE:
            digest = sha256_file_stream(final_path)
            if digest == EXPECTED_SHA256:
                print(f"ALREADY VERIFIED: {final_path} ({sz} bytes, sha256={digest})", flush=True)
                return
            print(f"Hash mismatch on existing file ({digest}); re-downloading.", flush=True)
        final_path.unlink()

    n_chunks = (EXPECTED_SIZE + CHUNK_SIZE - 1) // CHUNK_SIZE
    done_set: set[int] = set()
    if part_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("size") == EXPECTED_SIZE and meta.get("chunk_size") == CHUNK_SIZE:
                done_set = set(meta.get("done", []))
        except Exception:
            done_set = set()

    if not part_path.exists() or part_path.stat().st_size != EXPECTED_SIZE:
        done_set = set()
        with part_path.open("wb") as f:
            f.truncate(EXPECTED_SIZE)

    todo = [
        (i, i * CHUNK_SIZE, min(EXPECTED_SIZE - 1, (i + 1) * CHUNK_SIZE - 1))
        for i in range(n_chunks)
        if i not in done_set
    ]
    print(
        f"Downloading LongMemEval-M: total={EXPECTED_SIZE/1e6:.1f} MB, "
        f"chunks={n_chunks}, remaining={len(todo)}, workers={MAX_WORKERS}",
        flush=True,
    )

    t0 = time.time()
    bytes_done = sum(
        min(EXPECTED_SIZE, (i + 1) * CHUNK_SIZE) - i * CHUNK_SIZE for i in done_set
    )
    lock = threading.Lock()
    completed_since_flush = 0
    last_log = t0

    with part_path.open("r+b") as fh:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = [ex.submit(download_chunk, idx, s, e) for idx, s, e in todo]
            for fut in as_completed(futures):
                idx, start, data = fut.result()
                with lock:
                    fh.seek(start)
                    fh.write(data)
                    done_set.add(idx)
                    bytes_done += len(data)
                    completed_since_flush += 1
                    now = time.time()
                    if completed_since_flush >= 16 or len(done_set) == n_chunks:
                        fh.flush()
                        meta_path.write_text(
                            json.dumps(
                                {
                                    "size": EXPECTED_SIZE,
                                    "chunk_size": CHUNK_SIZE,
                                    "done": sorted(done_set),
                                }
                            ),
                            encoding="utf-8",
                        )
                        completed_since_flush = 0
                    if now - last_log >= 15.0 or len(done_set) == n_chunks:
                        pct = 100.0 * bytes_done / EXPECTED_SIZE
                        mb_s = (bytes_done / 1048576.0) / max(now - t0, 1e-6)
                        print(
                            f"  [{len(done_set)}/{n_chunks}] {pct:5.1f}% "
                            f"({bytes_done/1048576.0:.1f} MB, avg {mb_s:.2f} MB/s)",
                            flush=True,
                        )
                        last_log = now

    assert len(done_set) == n_chunks, f"Incomplete chunks: {len(done_set)}/{n_chunks}"
    print("Verifying SHA-256...", flush=True)
    digest = sha256_file_stream(part_path)
    assert digest == EXPECTED_SHA256, f"SHA-256 mismatch: {digest} != {EXPECTED_SHA256}"
    part_path.replace(final_path)
    if meta_path.exists():
        meta_path.unlink()
    print(f"SUCCESS: {final_path} sha256={digest} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
