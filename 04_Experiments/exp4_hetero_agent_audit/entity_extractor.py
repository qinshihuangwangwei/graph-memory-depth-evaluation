"""Deterministic local spaCy NER + noun-chunk entity extractor with offline caching.

STRICT ZERO-LEAKAGE CONTRACT:
- Accepts ONLY `ConversationSignal` (raw utterances + pure question texts).
- Physically has ZERO access to QA answers, evidence IDs, or category labels.
- Caches extracted per-utterance and per-question entity mentions to deterministic JSON
  with full 64-char SHA-256 checksums for reproducible offline runs.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from exp4_hetero_agent_audit.config import SPACY_MODEL_NAME, sha256_file
from exp4_hetero_agent_audit.data_loader import ConversationSignal

# Generic / purely conversational filler phrases that should NOT become bridge entities
ENTITY_STOPWORDS = frozenset({
    "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "we", "us", "our", "ours", "ourselves",
    "they", "them", "their", "theirs", "themselves",
    "this", "that", "these", "those", "who", "whom", "whose", "which", "what",
    "something", "anything", "everything", "nothing", "someone", "anyone",
    "everyone", "no one", "nobody", "somebody", "anybody", "everybody",
    "thing", "things", "stuff", "lot", "lots", "bit", "way", "time", "times",
    "day", "days", "week", "weeks", "month", "months", "year", "years",
    "today", "yesterday", "tomorrow", "tonight", "now", "here", "there",
    "one", "two", "three", "four", "five", "some", "many", "much", "more",
    "most", "other", "another", "all", "both", "each", "few", "several",
    "photo", "picture", "pic", "pics", "image", "photography",  # boilerplate BLIP words
    "good", "great", "nice", "awesome", "cool", "hey", "hi", "hello", "thanks",
})

# Keep informative NER entity types (exclude pure cardinal/ordinal/quantity noise)
KEEP_NER_LABELS = frozenset({
    "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT",
    "WORK_OF_ART", "LAW", "LANGUAGE", "DATE", "TIME",
})

_LEAD_DET_RE = re.compile(
    r"^(?:the|a|an|my|your|his|her|its|our|their|this|that|these|those|some|any)\s+",
    re.IGNORECASE,
)
_PUNCT_TRIM_RE = re.compile(r"^[^a-z0-9]+|[^a-z0-9]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_entity_surface(raw: str) -> str | None:
    """Deterministic canonicalization of an entity/concept mention."""
    s = _MULTI_SPACE_RE.sub(" ", raw.strip().lower())
    # Iteratively strip leading determiners/possessives
    for _ in range(2):
        s_new = _LEAD_DET_RE.sub("", s).strip()
        if s_new == s:
            break
        s = s_new
    s = _PUNCT_TRIM_RE.sub("", s).strip()
    if len(s) < 3:
        return None
    if s in ENTITY_STOPWORDS:
        return None
    # Drop pure numeric strings (keep years like 2022/2023 ONLY if 4-digit year 1900-2099)
    if s.isdigit():
        if len(s) == 4 and (1900 <= int(s) <= 2099):
            return s
        return None
    # Drop mentions made solely of stopwords
    toks = s.split()
    if all(t in ENTITY_STOPWORDS for t in toks):
        return None
    return s


def extract_mentions_from_doc(doc: Any) -> list[str]:
    """Extract deterministic entity/concept mentions from a spaCy Doc.

    Combines:
      1. Named entities (`doc.ents`) with informative entity types.
      2. Noun chunks (`doc.noun_chunks`) not covered by an identical/longer span
         in the same character range, lemmatizing non-proper head nouns to merge
         singular/plural forms deterministically.

    Preserves multiplicity (for TF bipartite edge weights `W_{ue} = tf(u, e)`).
    """
    spans: list[tuple[int, int, str]] = []
    occupied_chars: list[tuple[int, int]] = []

    # 1. Named entities first (higher priority)
    for ent in doc.ents:
        if ent.label_ not in KEEP_NER_LABELS:
            continue
        norm = normalize_entity_surface(ent.text)
        if norm is not None:
            spans.append((ent.start_char, ent.end_char, norm))
            occupied_chars.append((ent.start_char, ent.end_char))

    # 2. Noun chunks not strictly overlapping an already-extracted NER span
    for chunk in doc.noun_chunks:
        # Skip pronouns and pure determiner chunks
        if chunk.root.pos_ == "PRON":
            continue
        c_start, c_end = chunk.start_char, chunk.end_char
        # Check if an NER span already covers >= 50% of this chunk's characters
        chunk_len = max(1, c_end - c_start)
        overlapped = False
        for o_s, o_e in occupied_chars:
            ov = max(0, min(c_end, o_e) - max(c_start, o_s))
            if ov / chunk_len >= 0.5:
                overlapped = True
                break
        if overlapped:
            continue

        # Build canonical surface: keep proper nouns verbatim, lemmatize regular nouns
        tok_pieces = []
        for tok in chunk:
            if tok.is_punct or tok.is_space:
                continue
            if tok.pos_ == "DET" or tok.dep_ == "poss":
                continue
            if tok.pos_ == "PROPN":
                tok_pieces.append(tok.text.lower())
            else:
                lem = tok.lemma_.lower().strip()
                tok_pieces.append(lem if lem and lem != "-pron-" else tok.text.lower())
        if not tok_pieces:
            continue
        norm = normalize_entity_surface(" ".join(tok_pieces))
        if norm is not None:
            spans.append((c_start, c_end, norm))

    spans.sort(key=lambda x: (x[0], x[1], x[2]))
    return [s[2] for s in spans]


def load_spacy_nlp(model_name: str = SPACY_MODEL_NAME) -> Any:
    """Load local spaCy pipeline deterministically (never downloads at runtime)."""
    import spacy

    try:
        nlp = spacy.load(model_name)
    except OSError as exc:
        raise RuntimeError(
            f"HARD_FAIL: Local spaCy model '{model_name}' not installed in active environment."
        ) from exc
    return nlp


def extract_entities_for_signals(
    signals: tuple[ConversationSignal, ...],
    *,
    mode: str = "primary",
    cache_path: Path | None = None,
    nlp: Any | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Deterministically extract entities for all utterances & questions across conversations.

    Returns:
      - `extracted`: dict keyed by `sample_id` with:
          `utterance_mentions`: list[list[str]] (aligned with `utterances`)
          `question_mentions`: dict[qa_uid, list[str]] (aligned with `questions`)
          `meta`: provenance dict
      - `cache_sha256`: full 64-char SHA-256 of cache file if written/loaded.
    """
    if cache_path is not None and cache_path.exists():
        raw_obj = json.loads(cache_path.read_text(encoding="utf-8"))
        if raw_obj.get("meta", {}).get("mode") == mode and raw_obj.get("meta", {}).get("spacy_model") == SPACY_MODEL_NAME:
            return raw_obj, sha256_file(cache_path)

    if nlp is None:
        nlp = load_spacy_nlp(SPACY_MODEL_NAME)

    import spacy

    result: dict[str, Any] = {
        "meta": {
            "mode": mode,
            "spacy_model": SPACY_MODEL_NAME,
            "spacy_version": spacy.__version__,
            "model_version": nlp.meta.get("version", "unknown"),
            "zero_label_access": True,
        },
        "conversations": {},
    }

    for sig in signals:
        utt_texts = [u.ner_text_for_mode(mode) for u in sig.utterances]
        q_texts = [q.question_text for q in sig.questions]

        utt_mentions = [
            extract_mentions_from_doc(doc)
            for doc in nlp.pipe(utt_texts, batch_size=128)
        ]
        q_mentions_list = [
            extract_mentions_from_doc(doc)
            for doc in nlp.pipe(q_texts, batch_size=128)
        ]
        q_mentions = {
            q.qa_uid: q_mentions_list[i]
            for i, q in enumerate(sig.questions)
        }

        result["conversations"][sig.sample_id] = {
            "utterance_mentions": utt_mentions,
            "question_mentions": q_mentions,
        }

    cache_sha = None
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(result, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        cache_sha = sha256_file(cache_path)

    return result, cache_sha


def extract_answer_entities_posthoc(
    answer_texts: dict[str, str],
    *,
    nlp: Any | None = None,
) -> dict[str, list[str]]:
    """STRICTLY POST-HOC diagnostic entity extraction on answer texts for
    Query-Entity Overlap stratification ONLY. Never called upstream of retrieval."""
    if nlp is None:
        nlp = load_spacy_nlp(SPACY_MODEL_NAME)
    uids = sorted(answer_texts.keys())
    texts = [answer_texts[u] for u in uids]
    docs = list(nlp.pipe(texts, batch_size=128))
    out: dict[str, list[str]] = {}
    for uid, doc in zip(uids, docs):
        mentions = extract_mentions_from_doc(doc)
        if not mentions:
            # Fallback to normalized whole answer string if short single token
            norm = normalize_entity_surface(answer_texts[uid])
            if norm:
                mentions = [norm]
        out[uid] = sorted(set(mentions))
    return out
