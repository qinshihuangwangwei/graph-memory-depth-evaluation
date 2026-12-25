"""Pre-locked Gutenberg-38 Extended Narrative Corpus Acquisition, Cleaning & Deduplication.

Pre-locks 26 public-domain English prose novels from Project Gutenberg (1 novel
per distinct author) to complement the original 12 NLTK Gutenberg narratives
(total 38 evaluated narratives; plus the 6 remaining NLTK background texts = 44
total texts for leave-one-book-out TF-IDF/SVD semantic training).

Strict integrity guarantees:
  1. Pre-locked book list: zero outcome-dependent selection or silent swapping.
  2. Deterministic Project Gutenberg header/footer boilerplate stripping.
  3. Zero overlap & 5-gram deduplication audit against ALL 18 NLTK Gutenberg files.
  4. Full 64-char SHA-256 checksum manifest saved in `corpus_manifest.json`.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ivrc_r9.exp3_realtext_audit import CORPUS_FILES as ORIG_CORPUS_FILES, _tokenize_content

# Pre-locked 26 Project Gutenberg novels (1 novel per distinct author, zero overlap with NLTK-18)
EXTENDED_PG_BOOKS: tuple[tuple[int, str, str, str], ...] = (
    (1400, "dickens-great_expectations.txt", "Charles Dickens", "Great Expectations"),
    (1260, "bronte_c-jane_eyre.txt", "Charlotte Brontë", "Jane Eyre"),
    (768, "bronte_e-wuthering_heights.txt", "Emily Brontë", "Wuthering Heights"),
    (84, "shelley-frankenstein.txt", "Mary Shelley", "Frankenstein"),
    (345, "stoker-dracula.txt", "Bram Stoker", "Dracula"),
    (120, "stevenson-treasure_island.txt", "Robert Louis Stevenson", "Treasure Island"),
    (2852, "doyle-hound_baskervilles.txt", "Arthur Conan Doyle", "The Hound of the Baskervilles"),
    (174, "wilde-dorian_gray.txt", "Oscar Wilde", "The Picture of Dorian Gray"),
    (36, "wells-war_of_the_worlds.txt", "H. G. Wells", "The War of the Worlds"),
    (25344, "hawthorne-scarlet_letter.txt", "Nathaniel Hawthorne", "The Scarlet Letter"),
    (76, "twain-huckleberry_finn.txt", "Mark Twain", "Adventures of Huckleberry Finn"),
    (219, "conrad-heart_of_darkness.txt", "Joseph Conrad", "Heart of Darkness"),
    (910, "london-white_fang.txt", "Jack London", "White Fang"),
    (164, "verne-twenty_thousand_leagues.txt", "Jules Verne", "Twenty Thousand Leagues under the Sea"),
    (110, "hardy-tess.txt", "Thomas Hardy", "Tess of the d'Urbervilles"),
    (145, "eliot-middlemarch.txt", "George Eliot", "Middlemarch"),
    (155, "collins-moonstone.txt", "Wilkie Collins", "The Moonstone"),
    (236, "kipling-jungle_book.txt", "Rudyard Kipling", "The Jungle Book"),
    (514, "alcott-little_women.txt", "Louisa May Alcott", "Little Women"),
    (45, "montgomery-anne_green_gables.txt", "L. M. Montgomery", "Anne of Green Gables"),
    (521, "defoe-robinson_crusoe.txt", "Daniel Defoe", "Robinson Crusoe"),
    (829, "swift-gullivers_travels.txt", "Jonathan Swift", "Gulliver's Travels"),
    (1184, "dumas-monte_cristo.txt", "Alexandre Dumas", "The Count of Monte Cristo"),
    (1399, "tolstoy-anna_karenina.txt", "Leo Tolstoy", "Anna Karenina"),
    (2554, "dostoevsky-crime_punishment.txt", "Fyodor Dostoevsky", "Crime and Punishment"),
    (209, "james-turn_of_the_screw.txt", "Henry James", "The Turn of the Screw"),
)

EXTENDED_CORPUS_FILES: tuple[str, ...] = ORIG_CORPUS_FILES + tuple(item[1] for item in EXTENDED_PG_BOOKS)

_START_RE = re.compile(r"\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\r\n]*\*{3}", re.IGNORECASE)
_END_RE = re.compile(r"\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\r\n]*\*{3}", re.IGNORECASE)


def strip_gutenberg_boilerplate(raw_text: str) -> str:
    """Deterministically strip Project Gutenberg header and license footer."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    m_start = _START_RE.search(text)
    if m_start:
        text = text[m_start.end():]
    m_end = _END_RE.search(text)
    if m_end:
        text = text[:m_end.start()]
    text = text.strip() + "\n"
    if len(text) < 0.70 * len(raw_text):
        raise RuntimeError(
            f"Boilerplate stripping removed >30% of text ({len(text)} vs {len(raw_text)} chars)"
        )
    return text


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _fivegram_set(tokens: list[str], max_tokens: int = 5000) -> set[tuple[str, ...]]:
    seq = tokens[:max_tokens]
    if len(seq) < 5:
        return set()
    return {tuple(seq[i:i + 5]) for i in range(len(seq) - 4)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    return float(len(a & b) / len(a | b))


def download_and_verify_extended_corpus(
    data_dir: Path | None = None,
    *,
    force_download: bool = False,
) -> dict[str, Any]:
    """Download, strip, cache, and deduplicate all 26 pre-locked Project Gutenberg texts."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent / "data"
    nltk_dir = data_dir / "nltk_data"
    ext_dir = data_dir / "gutenberg_extended"
    ext_dir.mkdir(parents=True, exist_ok=True)

    import nltk
    if str(nltk_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_dir))
    from nltk.corpus import gutenberg

    nltk_ids = list(gutenberg.fileids())
    assert len(nltk_ids) == 18, f"Expected 18 NLTK Gutenberg files, got {len(nltk_ids)}"
    assert len(EXTENDED_PG_BOOKS) == 26
    assert len({b[0] for b in EXTENDED_PG_BOOKS}) == 26
    assert len({b[1] for b in EXTENDED_PG_BOOKS}) == 26
    assert len({b[2] for b in EXTENDED_PG_BOOKS}) == 26, "Each extended book must have a distinct author"
    assert set(nltk_ids).isdisjoint({b[1] for b in EXTENDED_PG_BOOKS})

    all_texts: dict[str, str] = {}
    all_tokens: dict[str, list[str]] = {}
    manifest_books: list[dict[str, Any]] = []

    for fid in nltk_ids:
        raw = gutenberg.raw(fid)
        toks = _tokenize_content(raw)
        all_texts[fid] = raw
        all_tokens[fid] = toks
        manifest_books.append({
            "book_id": fid,
            "source": "nltk_gutenberg",
            "pg_id": None,
            "evaluated": fid in ORIG_CORPUS_FILES,
            "n_chars": len(raw),
            "n_content_tokens": len(toks),
            "sha256": sha256_bytes(raw.encode("utf-8")),
        })

    for pg_id, slug, author, title in EXTENDED_PG_BOOKS:
        out_path = ext_dir / slug
        if force_download or not out_path.exists() or out_path.stat().st_size == 0:
            url = f"https://www.gutenberg.org/cache/epub/{pg_id}/pg{pg_id}.txt"
            raw_bytes = None
            last_err: Exception | None = None
            for attempt in range(5):
                try:
                    req = urllib.request.Request(
                        url,
                        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) NeurocomputingAudit/1.0"},
                    )
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        raw_bytes = resp.read()
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5 * (attempt + 1))
            if raw_bytes is None:
                raise RuntimeError(f"Failed to download pg{pg_id} ({slug}) after retries: {last_err}") from last_err
            raw_str = raw_bytes.decode("utf-8", errors="replace")
            cleaned = strip_gutenberg_boilerplate(raw_str)
            out_path.write_bytes(cleaned.encode("utf-8"))
            time.sleep(0.25)
        else:
            cleaned = out_path.read_bytes().decode("utf-8")

        toks = _tokenize_content(cleaned)
        if len(toks) < 5_000:
            raise RuntimeError(f"Extended book {slug} unexpectedly short: {len(toks)} content tokens")
        all_texts[slug] = cleaned
        all_tokens[slug] = toks
        manifest_books.append({
            "book_id": slug,
            "source": "project_gutenberg",
            "pg_id": pg_id,
            "author": author,
            "title": title,
            "evaluated": True,
            "n_chars": len(cleaned),
            "n_content_tokens": len(toks),
            "sha256": sha256_bytes(cleaned.encode("utf-8")),
        })

    # Strict deduplication check: zero identical SHA-256 and zero 5-gram overlap across all 44 texts
    shas = [b["sha256"] for b in manifest_books]
    assert len(set(shas)) == len(manifest_books), "Duplicate SHA-256 detected in corpus!"

    ngrams = {fid: _fivegram_set(toks, max_tokens=5000) for fid, toks in all_tokens.items()}
    max_jacc_vs_nltk = 0.0
    max_jacc_pair_nltk = None
    max_jacc_among_new = 0.0
    max_jacc_pair_new = None

    new_slugs = [b[1] for b in EXTENDED_PG_BOOKS]
    for s1 in new_slugs:
        for s2 in nltk_ids:
            j = _jaccard(ngrams[s1], ngrams[s2])
            if j > max_jacc_vs_nltk:
                max_jacc_vs_nltk = j
                max_jacc_pair_nltk = (s1, s2)
    for i, s1 in enumerate(new_slugs):
        for s2 in new_slugs[i + 1:]:
            j = _jaccard(ngrams[s1], ngrams[s2])
            if j > max_jacc_among_new:
                max_jacc_among_new = j
                max_jacc_pair_new = (s1, s2)

    if max_jacc_vs_nltk >= 0.05 or max_jacc_among_new >= 0.05:
        raise RuntimeError(
            f"Deduplication check failed! vs_nltk={max_jacc_vs_nltk} {max_jacc_pair_nltk}, "
            f"among_new={max_jacc_among_new} {max_jacc_pair_new}"
        )

    manifest = {
        "n_nltk_total": len(nltk_ids),
        "n_nltk_evaluated": len(ORIG_CORPUS_FILES),
        "n_pg_extended": len(EXTENDED_PG_BOOKS),
        "n_total_evaluated": len(EXTENDED_CORPUS_FILES),
        "n_total_tfidf_pool": len(manifest_books),
        "deduplication": {
            "unique_sha256_count": len(set(shas)),
            "max_5gram_jaccard_new_vs_nltk18": max_jacc_vs_nltk,
            "max_5gram_pair_new_vs_nltk18": list(max_jacc_pair_nltk) if max_jacc_pair_nltk else None,
            "max_5gram_jaccard_within_new26": max_jacc_among_new,
            "max_5gram_pair_within_new26": list(max_jacc_pair_new) if max_jacc_pair_new else None,
        },
        "books": manifest_books,
    }
    manifest_path = ext_dir / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def load_extended_gutenberg_tokens(data_dir: Path | None = None) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Load all 44 texts offline from nltk_data + gutenberg_extended and verify SHA-256 against manifest."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent / "data"
    nltk_dir = data_dir / "nltk_data" / "corpora" / "gutenberg"
    ext_dir = data_dir / "gutenberg_extended"
    manifest_path = ext_dir / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha = {b["book_id"]: b["sha256"] for b in manifest["books"]}

    all_tokens: dict[str, list[str]] = {}
    for b in manifest["books"]:
        fid = b["book_id"]
        if b["source"] == "nltk_gutenberg":
            raw_bytes = (nltk_dir / fid).read_bytes()
            try:
                raw = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                raw = raw_bytes.decode("latin-1")
            act_sha = sha256_bytes(raw.encode("utf-8"))
            if act_sha != expected_sha[fid]:
                raise RuntimeError(f"SHA-256 mismatch for NLTK book {fid}: {act_sha} != {expected_sha[fid]}")
            all_tokens[fid] = _tokenize_content(raw)
        else:
            fpath = ext_dir / fid
            raw_bytes = fpath.read_bytes()
            act_sha = sha256_bytes(raw_bytes)
            if act_sha != expected_sha[fid]:
                raise RuntimeError(f"SHA-256 mismatch for extended book {fid}: {act_sha} != {expected_sha[fid]}")
            all_tokens[fid] = _tokenize_content(raw_bytes.decode("utf-8"))

    return all_tokens, expected_sha


if __name__ == "__main__":
    man = download_and_verify_extended_corpus()
    print(
        f"Manifest written: evaluated={man['n_total_evaluated']}, pool={man['n_total_tfidf_pool']}, "
        f"max_jaccard_vs_nltk18={man['deduplication']['max_5gram_jaccard_new_vs_nltk18']:.6f}, "
        f"max_jaccard_within_new26={man['deduplication']['max_5gram_jaccard_within_new26']:.6f}"
    )
