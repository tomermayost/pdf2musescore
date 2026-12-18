"""Full-score left-margin instrument label consolidation and compatibility re-exports."""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Sequence
from typing import Optional

from musicxml_instruments import resolve_instrument

from ..instrument_names import (
    InstrumentPlaybackProfile,
    abbreviate_instrument_name,
    clean_instrument_label,
    expand_abbreviated_name,
    infer_instrument_profile,
    is_keyless_notation_instrument,
    is_percussion_instrument,
    is_recognized_instrument_label,
    looks_abbreviated_label,
    looks_low_quality_label,
)
from ..instrument_ocr import (
    InstrumentLabel,
    extract_header_instrument_label,
    extract_instrument_labels,
)
from ..ocr import run_rapidocr_on_crop

log = logging.getLogger(__name__)

# Backward-compatible private alias used by existing integration tests.
_run_rapidocr_on_crop = run_rapidocr_on_crop

__all__ = [
    "InstrumentLabel",
    "InstrumentPlaybackProfile",
    "_run_rapidocr_on_crop",
    "abbreviate_instrument_name",
    "clean_instrument_label",
    "consolidate_page_labels",
    "expand_abbreviated_name",
    "extract_header_instrument_label",
    "extract_instrument_labels",
    "infer_instrument_profile",
    "is_keyless_notation_instrument",
    "is_percussion_instrument",
    "is_recognized_instrument_label",
    "looks_abbreviated_label",
    "looks_low_quality_label",
]


def _label_quality_score(lbl: InstrumentLabel) -> tuple[int, int, int, int]:
    """Higher tuple means better label quality."""
    is_valid = 0 if lbl.is_fallback else 1
    is_good = 0 if looks_low_quality_label(lbl.full_name) else 1
    is_full_src = 0 if lbl.is_abbreviated_source else 1
    return (is_valid, is_good, is_full_src, len(lbl.full_name))


def _adopt_printed_sibling_abbreviation(
    cur: InstrumentLabel,
    siblings: Sequence[InstrumentLabel],
) -> Optional[str]:
    """Return a clean, matching printed abbreviation from continuation pages, if verified."""
    if cur.is_fallback or cur.is_abbreviated_source or looks_low_quality_label(cur.full_name):
        return None
    cur_res = resolve_instrument(cur.full_name)
    if cur_res.is_fallback_sound:
        return None

    has_in_key = bool(re.search(r"\bin\s+", cur.full_name, re.IGNORECASE))
    requires_slash = "/" in cur.full_name

    counts: Counter[str] = Counter()
    first_order: dict[str, int] = {}
    for order_idx, sib in enumerate(siblings):
        if not sib.is_abbreviated_source or sib.is_fallback or looks_low_quality_label(sib.full_name):
            continue
        abbr = sib.abbreviation.strip()
        if not abbr or re.search(r"\b[A-Za-z],\s", abbr) or re.search(r"[A-Za-z]\d+\.", abbr):
            continue
        if requires_slash and "/" not in abbr:
            continue
        expanded_abbr = expand_abbreviated_name(abbr)
        if expanded_abbr == abbr or not is_recognized_instrument_label(expanded_abbr):
            continue

        sib_res = resolve_instrument(sib.full_name)
        if sib_res.is_fallback_sound or sib_res.spec.key != cur_res.spec.key:
            continue
        if cur_res.part_designation is not None and sib_res.part_designation != cur_res.part_designation:
            continue
        if cur_res.written_key is not None and not has_in_key and sib_res.written_key != cur_res.written_key:
            continue

        counts[abbr] += 1
        first_order.setdefault(abbr, order_idx)

    if not counts:
        return None

    chosen = min(counts.keys(), key=lambda a: (-counts[a], len(a), first_order[a]))
    return chosen if chosen != cur.abbreviation else None


def consolidate_page_labels(pages_labels: Sequence[list[InstrumentLabel]]) -> list[InstrumentLabel]:
    """Select the richest label page, repair missing/garbled slots, and keep printed score abbreviations."""
    if not pages_labels:
        return []
    part_count = len(pages_labels[0])
    compatible = [pl for pl in pages_labels if len(pl) == part_count]
    if not compatible:
        return list(pages_labels[0])

    def _page_score(idx_pl: tuple[int, list[InstrumentLabel]]) -> tuple[int, int, int, int]:
        page_idx, pl = idx_pl
        good_count = sum(1 for lbl in pl if not lbl.is_fallback and not looks_low_quality_label(lbl.full_name))
        full_src_count = sum(1 for lbl in pl if not lbl.is_fallback and not lbl.is_abbreviated_source)
        total_len = sum(len(lbl.full_name) for lbl in pl if not lbl.is_fallback)
        return (good_count, full_src_count, total_len, -page_idx)

    best_idx, best_page = max(enumerate(compatible), key=_page_score)
    result = list(best_page)

    repaired = 0
    adopted_abbrs = 0
    for slot in range(part_count):
        cur = result[slot]
        if cur.is_fallback or looks_low_quality_label(cur.full_name):
            candidates = [pl[slot] for pl in compatible]
            best_cand = max(candidates, key=_label_quality_score)
            if _label_quality_score(best_cand) > _label_quality_score(cur):
                result[slot] = best_cand
                repaired += 1
                log.info(
                    "Repaired slot[%02d] label from %r to %r using sibling page",
                    slot,
                    cur.full_name,
                    best_cand.full_name,
                )
            continue

        printed_abbr = _adopt_printed_sibling_abbreviation(cur, [pl[slot] for pl in compatible])
        if printed_abbr is not None:
            result[slot] = InstrumentLabel(
                full_name=cur.full_name,
                abbreviation=printed_abbr,
                raw_ocr=cur.raw_ocr,
                is_fallback=cur.is_fallback,
                is_abbreviated_source=cur.is_abbreviated_source,
            )
            adopted_abbrs += 1
            log.debug(
                "Adopted printed score abbreviation for slot[%02d] (%r): %r -> %r",
                slot,
                cur.full_name,
                cur.abbreviation,
                printed_abbr,
            )

    log.info(
        "Consolidated instrument labels from page #%d/%d (%d slot(s) repaired, %d printed abbr(s) adopted)",
        best_idx + 1,
        len(compatible),
        repaired,
        adopted_abbrs,
    )
    return result
