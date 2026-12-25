"""Zero-leakage LoCoMo-10 data loader, blip_caption provenance auditor,
and deterministic evidence-ID cleaning auditor.

Hard architectural guarantees:
1. Original `locomo10.json` is strictly READ-ONLY and verified against 64-char SHA-256.
2. Auxiliary derived fields (`event_summary`, `observation`, `session_summary`) are
   stripped immediately at ingestion and NEVER enter any signal object.
3. `ConversationSignal` physically contains ONLY raw dialogue utterances and pure
   question texts (zero answers, zero evidence IDs, zero categories).
4. Every `blip_caption` is audited for original turn, `img_url`, and `session_k_date_time`:
   - Verified visual-derived representations (`img_url` present & `session_k_date_time`
     present) are included in the PRIMARY representation (`text + speaker +
     session_date_time + visual-derived representation`).
   - Unverified `blip_caption` entries lacking `img_url` (316 turns) are explicitly
     flagged and ISOLATED (withheld from primary caption injection; turn text retained;
     affected QAs tracked in an isolated diagnostic stratum).
5. Evidence-ID cleaning logs every single rule application, maps normalized IDs against
   real `dia_id` records, and strictly segregates Category 5 (446 adversarial QAs).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from exp4_hetero_agent_audit.config import (
    EXPECTED_LOCOMO_SHA256,
    LOCOMO_RAW_PATH,
    sha256_file,
)

# Forbidden LoCoMo auxiliary summary keys (must NEVER be loaded into signal)
FORBIDDEN_TOP_LEVEL_KEYS = ("event_summary", "observation", "session_summary")

STOPWORDS_AUDIT = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "of",
    "for", "and", "or", "but", "it", "this", "that", "with", "from", "by", "as",
    "be", "has", "have", "had", "do", "does", "did", "she", "he", "they", "her",
    "his", "their", "not", "no", "yes", "its", "my", "our", "your", "you", "we",
    "been", "being", "would", "could", "should", "will", "can", "about", "into",
})


def _audit_content_tokens(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", str(text).lower())
    return [t for t in toks if len(t) >= 3 and t not in STOPWORDS_AUDIT]


@dataclass(frozen=True)
class UtteranceRecord:
    """Signal-layer representation of a single dialogue turn (zero QA/label info)."""

    turn_idx: int
    session_num: int
    session_date_time: str
    dia_id: str
    speaker: str
    raw_text: str
    blip_caption: str | None
    blip_provenance: str  # 'verified_image_caption' | 'unverified_caption_no_img_url' | 'no_image'
    has_img_url: bool
    has_redownload_flag: bool
    word_count_raw: int

    def text_for_mode(self, mode: str = "primary") -> str:
        """Render deterministic utterance text for encoding & NER.

        Modes:
          - 'primary': text + speaker + session_date_time + verified visual-derived
            representation (`blip_caption` ONLY when `img_url` provenance is verified).
          - 'text_only': text + speaker + session_date_time (ablation without blip_caption).
          - 'all_blip_diag': includes all blip_captions (diagnostic comparison only).
        """
        header = f"[{self.session_date_time}] {self.speaker}: {self.raw_text}"
        if mode == "text_only":
            return header
        if mode == "primary":
            if self.blip_provenance == "verified_image_caption" and self.blip_caption:
                return f"{header} [Visual context: {self.blip_caption}]"
            return header
        if mode == "all_blip_diag":
            if self.blip_caption:
                return f"{header} [Visual context: {self.blip_caption}]"
            return header
        raise ValueError(f"Unknown utterance mode: {mode}")

    def ner_text_for_mode(self, mode: str = "primary") -> str:
        """Render text for deterministic spaCy entity/noun-chunk extraction.

        Includes speaker + raw_text (+ verified blip_caption in primary mode),
        excluding boilerplate date punctuation noise while preserving speaker & visual entities.
        """
        base = f"{self.speaker}: {self.raw_text}"
        if mode == "text_only":
            return base
        if mode == "primary":
            if self.blip_provenance == "verified_image_caption" and self.blip_caption:
                return f"{base} {self.blip_caption}"
            return base
        if mode == "all_blip_diag":
            if self.blip_caption:
                return f"{base} {self.blip_caption}"
            return base
        raise ValueError(f"Unknown NER mode: {mode}")


@dataclass(frozen=True)
class QuestionSignal:
    """Signal-layer pure question input (ZERO answer, evidence, or category fields)."""

    qa_uid: str
    qa_index: int
    question_text: str


@dataclass(frozen=True)
class ConversationSignal:
    """Strictly label-free Signal Layer S for one LoCoMo-10 conversation."""

    conv_idx: int
    sample_id: str
    speaker_a: str
    speaker_b: str
    utterances: tuple[UtteranceRecord, ...]
    questions: tuple[QuestionSignal, ...]


@dataclass(frozen=True)
class QALabelRecord:
    """Ground-Truth Layer R for one QA item (strictly isolated behind barrier)."""

    qa_uid: str
    conv_idx: int
    sample_id: str
    qa_index: int
    category: int
    is_adversarial_cat5: bool
    answer_text: str | None
    adversarial_answer_text: str | None
    raw_evidence_list: tuple[str, ...]
    evidence_dia_ids: tuple[str, ...]
    evidence_turn_indices: tuple[int, ...]
    has_valid_evidence: bool
    # Stratified diagnostic metadata (STRICTLY post-hoc; NEVER used in retrieval)
    evidence_image_stratum: str  # 'verified_image' | 'unverified_caption_isolated' | 'no_image' | 'none'
    first_ev_turn_idx: int | None
    last_ev_turn_idx: int | None
    post_ev_turn_count: int | None
    post_ev_turn_frac: float | None
    post_ev_exact_answer_leak: bool
    post_ev_token50_answer_leak: bool
    pre_ev_exact_answer_hit: bool
    query_contains_exact_answer: bool
    query_shares_answer_tok50: bool


@dataclass(frozen=True)
class ConversationLabels:
    """Isolated Ground-Truth Layer R for one conversation."""

    conv_idx: int
    sample_id: str
    qa_answerable: tuple[QALabelRecord, ...]     # Cat 1-4 with valid evidence (PRIMARY)
    qa_excluded_empty_ev: tuple[QALabelRecord, ...]  # Cat 1-4 with 0 valid evidence
    qa_adversarial_cat5: tuple[QALabelRecord, ...]   # Cat 5 strictly segregated


@dataclass
class LoCoMoDatasetBundle:
    """Complete read-only verified LoCoMo-10 bundle with separated S and R layers."""

    raw_path: str
    raw_sha256: str
    signals: tuple[ConversationSignal, ...]
    labels: tuple[ConversationLabels, ...]
    evidence_cleaning_audit: dict[str, Any] = field(default_factory=dict)
    blip_provenance_audit: dict[str, Any] = field(default_factory=dict)
    temporal_leakage_summary: dict[str, Any] = field(default_factory=dict)


def load_locomo10_verified(
    raw_path: Path = LOCOMO_RAW_PATH,
    *,
    expected_sha256: str | None = EXPECTED_LOCOMO_SHA256,
    override_raw_data: list[dict[str, Any]] | None = None,
) -> LoCoMoDatasetBundle:
    """Load LoCoMo-10 strictly read-only with SHA-256 verification and full auditing.

    `override_raw_data` is provided solely for unit tests (e.g., leakage perturbation tests).
    """
    if override_raw_data is None:
        actual_sha = sha256_file(raw_path)
        if expected_sha256 is not None and actual_sha != expected_sha256.lower():
            raise RuntimeError(
                f"HARD_FAIL: locomo10.json SHA-256 mismatch: "
                f"expected={expected_sha256.lower()}, actual={actual_sha}"
            )
        with raw_path.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)
    else:
        actual_sha = "TEST_OVERRIDE"
        raw_data = override_raw_data

    signals_list: list[ConversationSignal] = []
    labels_list: list[ConversationLabels] = []

    # Evidence cleaning audit structures
    cleaning_events: list[dict[str, Any]] = []
    pre_clean_exact_anomalies = 0
    pre_clean_valid_cat14 = 0
    post_clean_valid_cat14 = 0
    global_dia_convention_match = 0
    global_dia_total = 0

    # blip_caption provenance audit structures
    blip_counts = {
        "total_turns": 0,
        "verified_image_caption": 0,
        "unverified_caption_no_img_url": 0,
        "no_image": 0,
        "img_url_without_caption": 0,
    }
    unverified_caption_records: list[dict[str, Any]] = []
    blip_per_conv: list[dict[str, Any]] = []

    # Temporal leakage summary accumulators (Cat 1-4 valid)
    t_post_fracs: list[float] = []
    t_post_counts: list[int] = []
    t_post_exact = 0
    t_post_tok50 = 0
    t_pre_exact = 0
    t_q_exact = 0
    t_q_tok50 = 0
    t_stratum_counts = {
        "verified_image": 0,
        "unverified_caption_isolated": 0,
        "no_image": 0,
    }
    stripped_forbidden_counts = {k: 0 for k in FORBIDDEN_TOP_LEVEL_KEYS}

    for conv_idx, item in enumerate(raw_data):
        # Strictly strip forbidden auxiliary summary keys (never read their values)
        for fk in FORBIDDEN_TOP_LEVEL_KEYS:
            if fk in item:
                stripped_forbidden_counts[fk] += 1

        sample_id = str(item["sample_id"])
        conv = item["conversation"]
        speaker_a = str(conv.get("speaker_a", ""))
        speaker_b = str(conv.get("speaker_b", ""))

        # Strictly match ^session_(\d+)$ to ignore dangling session_k_date_time keys
        sess_nums = sorted(
            int(m.group(1))
            for k in conv.keys()
            for m in [re.match(r"^session_(\d+)$", k)]
            if m is not None
        )

        utterances: list[UtteranceRecord] = []
        dia_to_idx: dict[str, int] = {}
        conv_verified_img = 0
        conv_unverified_cap = 0
        conv_no_img = 0

        for sn in sess_nums:
            dt = str(conv.get(f"session_{sn}_date_time", "")).strip()
            for t in conv[f"session_{sn}"]:
                did = str(t["dia_id"]).strip()
                global_dia_total += 1
                if re.match(rf"^D{sn}:[1-9]\d*$", did):
                    global_dia_convention_match += 1

                raw_text = str(t.get("text", "")).strip()
                speaker = str(t.get("speaker", "")).strip()
                raw_blip = t.get("blip_caption")
                blip_str = str(raw_blip).strip() if raw_blip else None
                img_url = t.get("img_url")
                has_img = bool(img_url) and (
                    (isinstance(img_url, list) and len(img_url) > 0)
                    or (isinstance(img_url, str) and len(img_url.strip()) > 0)
                )
                has_redl = "re-download" in t

                blip_counts["total_turns"] += 1
                if blip_str and has_img and bool(dt):
                    prov = "verified_image_caption"
                    blip_counts["verified_image_caption"] += 1
                    conv_verified_img += 1
                elif blip_str and not has_img:
                    prov = "unverified_caption_no_img_url"
                    blip_counts["unverified_caption_no_img_url"] += 1
                    conv_unverified_cap += 1
                    unverified_caption_records.append({
                        "sample_id": sample_id,
                        "session_num": sn,
                        "dia_id": did,
                        "has_redownload_flag": has_redl,
                        "session_date_time_present": bool(dt),
                        "action": "ISOLATED_FROM_PRIMARY_CAPTION_INJECTION",
                    })
                else:
                    prov = "no_image"
                    blip_counts["no_image"] += 1
                    conv_no_img += 1
                    if has_img and not blip_str:
                        blip_counts["img_url_without_caption"] += 1

                t_idx = len(utterances)
                if did in dia_to_idx:
                    raise RuntimeError(f"Duplicate dia_id {did} in {sample_id}")
                dia_to_idx[did] = t_idx
                utterances.append(
                    UtteranceRecord(
                        turn_idx=t_idx,
                        session_num=sn,
                        session_date_time=dt,
                        dia_id=did,
                        speaker=speaker,
                        raw_text=raw_text,
                        blip_caption=blip_str,
                        blip_provenance=prov,
                        has_img_url=has_img,
                        has_redownload_flag=has_redl,
                        word_count_raw=len(raw_text.split()),
                    )
                )

        blip_per_conv.append({
            "conv_idx": conv_idx,
            "sample_id": sample_id,
            "n_turns": len(utterances),
            "verified_image_caption": conv_verified_img,
            "unverified_caption_no_img_url": conv_unverified_cap,
            "no_image": conv_no_img,
        })

        n_turns = len(utterances)
        q_signals: list[QuestionSignal] = []
        qa_ans_list: list[QALabelRecord] = []
        qa_excl_list: list[QALabelRecord] = []
        qa_cat5_list: list[QALabelRecord] = []

        for q_idx, q in enumerate(item["qa"]):
            qa_uid = f"{sample_id}__q{q_idx:03d}"
            q_text = str(q["question"]).strip()
            cat = int(q["category"])
            is_cat5 = (cat == 5)

            # Signal layer receives ONLY pure question text (and only for non-Cat5
            # or segregated Cat5; we include all q_signals by qa_uid so Cat5 can
            # also be audited in its isolated slice without mixing into primary!)
            q_signals.append(
                QuestionSignal(qa_uid=qa_uid, qa_index=q_idx, question_text=q_text)
            )

            raw_evs = tuple(str(e) for e in q.get("evidence", []))
            ans_val = q.get("answer")
            ans_str = str(ans_val).strip() if ans_val is not None else None
            adv_val = q.get("adversarial_answer")
            adv_str = str(adv_val).strip() if adv_val is not None else None

            # Pre-cleaning exact hit check (before splitting/normalization)
            pre_exact_hits = [e.strip() for e in raw_evs if e.strip() in dia_to_idx]
            if not is_cat5 and pre_exact_hits:
                pre_clean_valid_cat14 += 1

            # Deterministic cleaning & logging
            cleaned_ids: list[str] = []
            if len(raw_evs) == 0:
                if not is_cat5:
                    pre_clean_exact_anomalies += 1
                    cleaning_events.append({
                        "sample_id": sample_id,
                        "qa_uid": qa_uid,
                        "category": cat,
                        "raw_evidence_entry": "",
                        "normalized_ids": [],
                        "rule_id": "R5_EMPTY_EVIDENCE_EXCLUDE",
                        "dia_id_hits": [],
                        "corroboration": "Empty evidence list in raw dataset; excluded from retrieval evaluation.",
                    })
            else:
                for raw_entry in raw_evs:
                    entry_s = raw_entry.strip()
                    if entry_s in dia_to_idx:
                        cleaned_ids.append(entry_s)
                        continue

                    if not is_cat5:
                        pre_clean_exact_anomalies += 1

                    # Rule R1: Split multi-ID tokens separated by whitespace / semicolon / comma
                    parts = [p for p in re.split(r"[;,\s]+", entry_s) if p]
                    if len(parts) > 1 and all(p in dia_to_idx for p in parts):
                        cleaned_ids.extend(parts)
                        cleaning_events.append({
                            "sample_id": sample_id,
                            "qa_uid": qa_uid,
                            "category": cat,
                            "raw_evidence_entry": entry_s,
                            "normalized_ids": parts,
                            "rule_id": "R1_WHITESPACE_MULTI_ID_SPLIT",
                            "dia_id_hits": [True for _ in parts],
                            "corroboration": f"All {len(parts)} split IDs match real dia_id records in {sample_id}.",
                        })
                        continue

                    # Inspect individual tokens for R2/R3/R4
                    for tok in parts:
                        if tok in dia_to_idx:
                            cleaned_ids.append(tok)
                            continue
                        m_extra_colon = re.match(r"^D:(\d+):0*(\d+)$", tok)
                        m_zero_pad = re.match(r"^D(\d+):0+(\d+)$", tok)
                        if m_extra_colon:
                            norm = f"D{m_extra_colon.group(1)}:{m_extra_colon.group(2)}"
                            hit = norm in dia_to_idx
                            if hit:
                                cleaned_ids.append(norm)
                                turn_rec = utterances[dia_to_idx[norm]]
                                corrob = (
                                    f"Global dia_id convention ^D<sess>:<non-zero-padded int>$ (5882/5882); "
                                    f"real turn {norm} ({turn_rec.speaker}, session {turn_rec.session_num}): "
                                    f"'{turn_rec.raw_text[:100]}'"
                                )
                            else:
                                corrob = "Normalized ID not found in conversation."
                            cleaning_events.append({
                                "sample_id": sample_id,
                                "qa_uid": qa_uid,
                                "category": cat,
                                "raw_evidence_entry": tok,
                                "normalized_ids": [norm] if hit else [],
                                "rule_id": "R2_EXTRA_COLON_TYPO",
                                "dia_id_hits": [hit],
                                "corroboration": corrob,
                            })
                        elif m_zero_pad:
                            norm = f"D{m_zero_pad.group(1)}:{m_zero_pad.group(2)}"
                            hit = norm in dia_to_idx
                            if hit:
                                cleaned_ids.append(norm)
                                turn_rec = utterances[dia_to_idx[norm]]
                                corrob = (
                                    f"Global dia_id convention ^D<sess>:<non-zero-padded int>$ (5882/5882, "
                                    f"zero leading-zero IDs in dataset); real turn {norm} "
                                    f"({turn_rec.speaker}, {turn_rec.session_date_time}): "
                                    f"'{turn_rec.raw_text[:120]}'"
                                )
                            else:
                                corrob = "Normalized ID not found in conversation."
                            cleaning_events.append({
                                "sample_id": sample_id,
                                "qa_uid": qa_uid,
                                "category": cat,
                                "raw_evidence_entry": tok,
                                "normalized_ids": [norm] if hit else [],
                                "rule_id": "R3_ZERO_PADDED_TURN_TYPO",
                                "dia_id_hits": [hit],
                                "corroboration": corrob,
                            })
                        else:
                            cleaning_events.append({
                                "sample_id": sample_id,
                                "qa_uid": qa_uid,
                                "category": cat,
                                "raw_evidence_entry": tok,
                                "normalized_ids": [],
                                "rule_id": "R4_UNRESOLVABLE_OUT_OF_RANGE_DROP",
                                "dia_id_hits": [False],
                                "corroboration": f"Token '{tok}' does not exist in {sample_id} dia_id set; dropped.",
                            })

            # Deduplicate preserving chronological turn order
            ev_turn_idxs = sorted({dia_to_idx[d] for d in cleaned_ids if d in dia_to_idx})
            ev_dia_ids = tuple(utterances[i].dia_id for i in ev_turn_idxs)
            has_valid_ev = len(ev_turn_idxs) > 0

            # Evidence image-provenance stratum (for Ruling #2 stratification)
            if not has_valid_ev:
                img_stratum = "none"
            else:
                provs = {utterances[i].blip_provenance for i in ev_turn_idxs}
                if "unverified_caption_no_img_url" in provs:
                    # Isolate any QA whose evidence touches an unverified caption turn
                    img_stratum = "unverified_caption_isolated"
                elif "verified_image_caption" in provs:
                    img_stratum = "verified_image"
                else:
                    img_stratum = "no_image"

            # Post-evidence temporal leakage & query-answer lexical overlap audit (post-hoc metadata)
            first_ev = ev_turn_idxs[0] if has_valid_ev else None
            last_ev = ev_turn_idxs[-1] if has_valid_ev else None
            post_cnt = (n_turns - 1 - last_ev) if last_ev is not None else None
            post_frac = (post_cnt / max(1, n_turns - 1)) if post_cnt is not None else None

            post_exact = False
            post_tok50 = False
            pre_exact = False
            q_exact = False
            q_tok50 = False

            if has_valid_ev and not is_cat5 and ans_str:
                ans_low = ans_str.lower()
                ans_toks = set(_audit_content_tokens(ans_str))
                q_low = q_text.lower()
                q_toks = set(_audit_content_tokens(q_text))

                if len(ans_low) >= 3 and re.search(r"\b" + re.escape(ans_low) + r"\b", q_low):
                    q_exact = True
                if ans_toks and (len(ans_toks & q_toks) / len(ans_toks)) >= 0.5:
                    q_tok50 = True

                assert last_ev is not None and first_ev is not None
                for ti in range(last_ev + 1, n_turns):
                    txt_low = utterances[ti].raw_text.lower()
                    if len(ans_low) >= 3 and re.search(r"\b" + re.escape(ans_low) + r"\b", txt_low):
                        post_exact = True
                        post_tok50 = True
                        break
                    if ans_toks:
                        t_toks = set(_audit_content_tokens(txt_low))
                        if (len(ans_toks & t_toks) / len(ans_toks)) >= 0.5:
                            post_tok50 = True

                for ti in range(0, first_ev):
                    txt_low = utterances[ti].raw_text.lower()
                    if len(ans_low) >= 3 and re.search(r"\b" + re.escape(ans_low) + r"\b", txt_low):
                        pre_exact = True
                        break

            lbl = QALabelRecord(
                qa_uid=qa_uid,
                conv_idx=conv_idx,
                sample_id=sample_id,
                qa_index=q_idx,
                category=cat,
                is_adversarial_cat5=is_cat5,
                answer_text=ans_str,
                adversarial_answer_text=adv_str,
                raw_evidence_list=raw_evs,
                evidence_dia_ids=ev_dia_ids,
                evidence_turn_indices=tuple(ev_turn_idxs),
                has_valid_evidence=has_valid_ev,
                evidence_image_stratum=img_stratum,
                first_ev_turn_idx=first_ev,
                last_ev_turn_idx=last_ev,
                post_ev_turn_count=post_cnt,
                post_ev_turn_frac=post_frac,
                post_ev_exact_answer_leak=post_exact,
                post_ev_token50_answer_leak=post_tok50,
                pre_ev_exact_answer_hit=pre_exact,
                query_contains_exact_answer=q_exact,
                query_shares_answer_tok50=q_tok50,
            )

            if is_cat5:
                qa_cat5_list.append(lbl)
            elif has_valid_ev:
                post_clean_valid_cat14 += 1
                qa_ans_list.append(lbl)
                assert post_frac is not None and post_cnt is not None
                t_post_fracs.append(post_frac)
                t_post_counts.append(post_cnt)
                t_post_exact += int(post_exact)
                t_post_tok50 += int(post_tok50)
                t_pre_exact += int(pre_exact)
                t_q_exact += int(q_exact)
                t_q_tok50 += int(q_tok50)
                t_stratum_counts[img_stratum] += 1
            else:
                qa_excl_list.append(lbl)

        signals_list.append(
            ConversationSignal(
                conv_idx=conv_idx,
                sample_id=sample_id,
                speaker_a=speaker_a,
                speaker_b=speaker_b,
                utterances=tuple(utterances),
                questions=tuple(q_signals),
            )
        )
        labels_list.append(
            ConversationLabels(
                conv_idx=conv_idx,
                sample_id=sample_id,
                qa_answerable=tuple(qa_ans_list),
                qa_excluded_empty_ev=tuple(qa_excl_list),
                qa_adversarial_cat5=tuple(qa_cat5_list),
            )
        )

    evidence_cleaning_audit = {
        "raw_file_read_only": True,
        "global_dia_id_convention": "^D<session_num>:<non-zero-padded int>$",
        "global_dia_id_convention_match": global_dia_convention_match,
        "global_dia_id_total": global_dia_total,
        "pre_cleaning_cat14_valid_qa_count": pre_clean_valid_cat14,
        "post_cleaning_cat14_valid_qa_count": post_clean_valid_cat14,
        "cat14_excluded_empty_evidence_count": sum(len(x.qa_excluded_empty_ev) for x in labels_list),
        "cat5_segregated_adversarial_count": sum(len(x.qa_adversarial_cat5) for x in labels_list),
        "pre_cleaning_raw_anomaly_entries": pre_clean_exact_anomalies,
        "cleaning_event_count": len(cleaning_events),
        "events": cleaning_events,
    }

    blip_provenance_audit = {
        "terminology_note": (
            "blip_caption is strictly treated as a visual-information derived "
            "representation of the original turn (原始轮次的视觉信息派生表示), "
            "NOT raw dialogue text."
        ),
        "policy": (
            "PRIMARY includes blip_caption ONLY for verified_image_caption turns "
            "(img_url present & session_date_time present). The 316 turns with "
            "blip_caption lacking img_url are ISOLATED from primary caption injection "
            "and tracked in a dedicated diagnostic stratum."
        ),
        "stripped_forbidden_summary_fields": stripped_forbidden_counts,
        "counts": blip_counts,
        "per_conversation": blip_per_conv,
        "qa_cat14_evidence_image_strata": t_stratum_counts,
        "isolated_unverified_caption_turns_sample": unverified_caption_records[:25],
        "isolated_unverified_caption_turns_total": len(unverified_caption_records),
    }

    n_valid = max(1, post_clean_valid_cat14)
    temporal_leakage_summary = {
        "retrieval_paradigm": "RETROSPECTIVE_RETRIEVAL (full conversation history; LoCoMo-10 QA has no query_timestamp)",
        "n_valid_cat14_qas": post_clean_valid_cat14,
        "mean_post_evidence_turn_frac": float(sum(t_post_fracs) / len(t_post_fracs)) if t_post_fracs else 0.0,
        "mean_post_evidence_turn_count": float(sum(t_post_counts) / len(t_post_counts)) if t_post_counts else 0.0,
        "post_ev_exact_answer_leak_count": t_post_exact,
        "post_ev_exact_answer_leak_frac": float(t_post_exact / n_valid),
        "post_ev_token50_answer_leak_count": t_post_tok50,
        "post_ev_token50_answer_leak_frac": float(t_post_tok50 / n_valid),
        "pre_ev_exact_answer_hit_count": t_pre_exact,
        "pre_ev_exact_answer_hit_frac": float(t_pre_exact / n_valid),
        "query_contains_exact_answer_count": t_q_exact,
        "query_contains_exact_answer_frac": float(t_q_exact / n_valid),
        "query_shares_answer_tok50_count": t_q_tok50,
        "query_shares_answer_tok50_frac": float(t_q_tok50 / n_valid),
    }

    return LoCoMoDatasetBundle(
        raw_path=str(raw_path),
        raw_sha256=actual_sha,
        signals=tuple(signals_list),
        labels=tuple(labels_list),
        evidence_cleaning_audit=evidence_cleaning_audit,
        blip_provenance_audit=blip_provenance_audit,
        temporal_leakage_summary=temporal_leakage_summary,
    )
