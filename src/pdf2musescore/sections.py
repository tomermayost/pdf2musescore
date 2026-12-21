"""Mid-page section/piece heading OCR detection, validation, and MusicXML injection."""

from __future__ import annotations

import logging
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .instrument_names import is_recognized_instrument_label
from .ocr import overlaps_excluded_box, run_rapidocr_on_crop
from .tempo import parse_expression_tokens, parse_tempo_text
from .xml_common import SECTION_BAR_STYLES, insert_child_in_order

log = logging.getLogger(__name__)

_SCORE_HEADER_ORDER: tuple[str, ...] = (
    "work",
    "movement-number",
    "movement-title",
    "identification",
    "defaults",
    "credit",
    "part-list",
    "part",
)
SCORE_HEADER_ORDER_IDX: dict[str, int] = {tag: i for i, tag in enumerate(_SCORE_HEADER_ORDER)}

_ROMAN_MOVEMENT_NUM_PAT = r"(?:X{1,3}(?:IX|IV|V?I{0,3})|IX|IV|VI{0,3}|I{1,3})"

_NUMBERED_PREFIX_RE = re.compile(rf"^(?:\d{{1,3}}[\.\)]\s+|{_ROMAN_MOVEMENT_NUM_PAT}\.\s+)")

_MOVEMENT_PREFIX_RE = re.compile(
    rf"^(?:{_ROMAN_MOVEMENT_NUM_PAT}\.\s+|"
    r"(?i:No\.?\s*\d+\b|Nr\.?\s*\d+\b|Mvt\.?\s*[IVXLCDM\d]+\b|"
    r"Mov(?:ement)?\.?\s*[IVXLCDM\d]+\b|Part\s+[IVXLCDM\d]+\b|"
    r"Act\s+[IVXLCDM\d]+\b|Scene\s+[IVXLCDM\d]+\b|\d{1,2}[\.\)]\s+))"
)

_TITLE_BOILERPLATE_RE = re.compile(
    r"\b(?:copyright|all\s+rights\s+reserved|printed\s+in|international\s+copyright|"
    r"southern\s+music|page\s+\d+|edition|full\s+score|conductor)\b",
    re.IGNORECASE,
)

_CATALOG_CODE_RE = re.compile(r"^(?:[A-Z]{1,3}-?\d{2,5}|-?\d{3,5})$")

_EDITION_PLATE_RE = re.compile(
    r"^(?:"
    r"(?:[A-Z]\.\s*){2,}(?:[IVXLCDM]+\b|\d+)"
    r"|[A-Z]\.\s*&\s*[A-Z]\.\s*(?:[IVXLCDM]+\b|\d+)"
    r"|(?i:(?:pl\.?\s*nr\.?|plate\s*(?:no\.?|nr\.?)?|pub\.?\s*no\.?)\s*[\dIVXLCDM]+)"
    r"|(?i:ed\.?\s*(?:peters|schott|breitkopf|barenreiter|henle|novello|schirmer|kalmus|dover|ricordi|durand|universal)\s*(?:no\.?\s*|nr\.?\s*)?\d+)"
    r"|(?i:ed\.?\s*(?:no\.?|nr\.?)\s*\d+)"
    r")"
)

_CREDIT_LINE_RE = re.compile(
    r"^(?:(?:words\s*(?:and|&)\s*music|music\s*(?:and|&)\s*words|"
    r"arr\.?|arranged|music|words|lyrics|text|edited|composed|"
    r"transcribed|orchestrated|adapted|harmonized|translated)\s+by\b"
    r"|arr\.\s+)",
    re.IGNORECASE,
)

_NON_TITLE_CUE_RE = re.compile(
    r"^(?:"
    r"fine|d\.?\s*s\.?(?:\s+al\s+(?:fine|coda))?|d\.?\s*c\.?(?:\s+al\s+(?:fine|coda))?|"
    r"al\s+(?:fine|coda)|to\s+coda|coda|segno|dal\s+segno|da\s+capo|"
    r"simile|sim\.|tacet|solo|tutti|one|all|attacca|v\.?\s*s\.?|"
    r"alleluia|amen|"
    r"(?:1st|2nd|first|second)\s+time\s+only|"
    r"dim\.?|cresc\.?|decresc\.?|rall\.?(?:\s+al\s+fine)?|rit\.?(?:\s+al\s+fine)?|"
    r"accel\.?|espr\.?|espress\.?|espressivo|cantabile|dolce|appassionato|scherzando|maestoso|"
    r"legato|staccato|marcato|poco\s+a\s+poco|a\s+tempo|subito|"
    r"(?:sempre\s+|poc{1,2}o\s+)?(?:pizzicato|pizz\.{0,3}|ar[cç]o\.?)"
    r")[\.\!\:\;]*$",
    re.IGNORECASE,
)

_FORM_TITLE_WORDS_RE = re.compile(
    r"\b(?:chorus|chorale|prelude|fugue|aria|finale|overture|suite|sonata|"
    r"symphony|concerto|march|hymn|anthem|motet|mass|psalm|passion|"
    r"interlude|postlude|fantasia|toccata|invention|partita|canon|ricercar|"
    r"etude|study|variation|variations|movement|nocturne|serenade|elegy|romance)\b",
    re.IGNORECASE,
)

_MOVEMENT_HEADING_ANCHORED_RE = re.compile(
    rf"^(?:(?:{_ROMAN_MOVEMENT_NUM_PAT}\.|(?i:No\.?\s*\d+[:.\-]?|Nr\.?\s*\d+[:.\-]?)|\d{{1,2}}[\.\)])\s+)?"
    r"(?i:prelude|praeludium|praludium|preludio|allemande|courante|corrente|sarabande|sarabanda|"
    r"gigue|giga|menuet|menuett|menuetto|minuet|minuetto|bourree|gavotte|gavotta|loure|passepied|"
    r"polonaise|polacca|rondeau|rondo|chaconne|ciaccona|passacaglia|badinerie|air|aria|"
    r"siciliana|sicilienne|forlane|forlana|musette|rigaudon|tambourin|pavane|galliard|hornpipe|"
    r"fugue|fuga|fughetta|sinfonia|ouverture|overture|sonata|sonatina|sonatine|scherzo|trio|"
    r"cadenza|caprice|capriccio|impromptu|intermezzo|ballade|berceuse|barcarolle|bagatelle|"
    r"humoresque|rhapsody|rhapsodie|pastorale|waltz|valse|walzer|mazurka|polka|tango|march|"
    r"marche|marsch|reverie|melodie|chorale|chorus|finale|interlude|postlude|prologue|epilogue|"
    r"introit|introduction|introduzione|vorspiel|recitative|recitativo|cavatina|kyrie|gloria|"
    r"credo|sanctus|benedictus|agnus\s+dei|requiem|fantasia|fantasy|fantasie|fantaisie|toccata|"
    r"invention|partita|canon|kanon|ricercar|etude|study|variation|variations|theme|thema|"
    r"nocturne|serenade|serenata|elegy|elegie|romance|romanze|divertimento|tarantella|bolero|"
    r"habanera|hymn|anthem|motet|mass|psalm|passion)\b"
)

_DANCE_TEMPO_QUALIFIER_RE = re.compile(
    r"\b(?:tempo|lente|lento|lent|lentement|alla|mouvement\s+de|in\s+tempo|a\s+tempo|"
    r"moderato|modere|allegro|allegretto|andante|andantino|adagio|vivace|vivo|presto|"
    r"grave|largo|maestoso|sostenuto|animato|dolce|espressivo|cantabile|rubato|grazioso|"
    r"giocoso|brillante|con\s+moto|con\s+brio|con\s+fuoco|sehr|langsam|schnell|massig|"
    r"bewegt|ruhig|lebhaft)\b",
    re.IGNORECASE,
)

_DATE_LINE_RE = re.compile(
    r"(?:^march\s+\d{1,4}\b|\b(?:1[5-9]\d{2}|20\d{2})\b)",
    re.IGNORECASE,
)

_RUNNING_PART_QUALIFIER_RE = re.compile(
    r"^(?:t\.?\s*c\.?|b\.?\s*c\.?|in\s+[a-g](?:b|#|\s*flat|\s*sharp)?|\d{1,2}|[ivx]{1,4})$",
    re.IGNORECASE,
)

_ROMAN_ONLY_RE = re.compile(r"^[IVXLCDM]+$")
_RUN3_ASCII_RE = re.compile(r"([A-Za-z])\1{2,}")
_RUN4_ASCII_RE = re.compile(r"([A-Za-z])\1{3,}")
_TOKEN_EDGE_PUNCT = ".,;:!?-"


def fold_accents(text: str) -> str:
    """Fold Unicode accents/diacritics to base characters via NFKD combining-mark stripping."""
    normalized = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def insert_score_header_child(root: ET.Element, child: ET.Element) -> None:
    """Insert ``child`` into ``<score-partwise>`` root following MusicXML 4.0 header order."""
    insert_child_in_order(root, child, SCORE_HEADER_ORDER_IDX)


def _set_movement_title(root: ET.Element, title: str) -> ET.Element:
    """Set ``<movement-title>`` text, creating and inserting it in MusicXML 4.0 order if absent."""
    mt_el = root.find("movement-title")
    if mt_el is None:
        mt_el = ET.Element("movement-title")
        insert_score_header_child(root, mt_el)
    mt_el.text = title
    return mt_el


@dataclass(frozen=True)
class _BandOcrResult:
    """Merged page-coordinate OCR lines and horizontal bounds for a scanned vertical band."""

    merged_page_boxes: list[tuple[float, float, float, float, str]]
    y0: int
    y1: int
    x_left_bound: float
    x_right_bound: float
    sys_w: float
    sys_cx: float


@dataclass(frozen=True)
class SectionHeading:
    """Detected centered section or movement heading above a system."""

    title: str
    raw_ocr: str
    x_left: float
    x_right: float
    y_top: float
    y_bottom: float
    score: float = 0.0


def is_section_heading_direction(direction: ET.Element) -> bool:
    """Return True if ``direction`` is a MusicXML section/movement heading injected by ``_mark_movement_start`` or ``apply_section_heading``."""
    if direction.tag != "direction":
        return False
    if (
        direction.find(".//metronome") is not None
        or direction.find(".//sound[@tempo]") is not None
        or direction.find(".//rehearsal") is not None
        or direction.find(".//dynamics") is not None
    ):
        return False
    for w_el in direction.findall("./direction-type/words"):
        if (
            w_el.get("font-weight") == "bold"
            and w_el.get("font-size") == "14"
            and (w_el.text or "").strip()
        ):
            return True
    return False


def has_section_heading(measure: ET.Element) -> bool:
    """Return True if ``measure`` carries a direct section heading ``<direction>``."""
    return any(is_section_heading_direction(d) for d in measure.findall("direction"))


def is_garbled_page_title(text: str) -> bool:
    """Return True when a page-top OCR title looks severely fragmented, unbalanced, or music-glyph gibberish.

    Flags unbalanced parentheses, wide whitespace fragmentation, mostly single-character tokens, and
    repeated-letter ASCII runs (>=2 non-Roman alpha tokens with >=3 identical consecutive letters where
    at least one has >=4, e.g. ``'cB. ffffe cfcc ffefffeff fffff'``).
    """
    raw = (text or "").strip()
    if not raw:
        return False

    if raw.count("(") != raw.count(")") and (
        re.search(r"\s{2,}", raw) or raw.endswith(")") or raw.startswith("(")
    ):
        return True

    multi_gaps = re.findall(r"\s{2,}", raw)
    if any(len(g) >= 4 for g in multi_gaps):
        return True

    if len(multi_gaps) >= 2:
        tokens = [t for t in raw.split() if t]
        short_alpha = sum(1 for t in tokens if t.isalpha() and len(t) <= 3)
        if tokens and short_alpha >= max(2, len(tokens) - 1):
            return True

    tokens = [t for t in raw.split() if t]
    if len(tokens) >= 4:
        single_chars = sum(1 for t in tokens if len(t) == 1 and t.lower() not in ("a", "i"))
        if single_chars / len(tokens) >= 0.5:
            return True

    run3_tokens = 0
    has_run4 = False
    for tok in tokens:
        stripped = tok.strip(_TOKEN_EDGE_PUNCT)
        if not stripped or not stripped.isascii() or not stripped.isalpha():
            continue
        if _ROMAN_ONLY_RE.match(stripped):
            continue
        if _RUN3_ASCII_RE.search(stripped):
            run3_tokens += 1
            if _RUN4_ASCII_RE.search(stripped):
                has_run4 = True
    if run3_tokens >= 2 and has_run4:
        log.debug(
            "Rejected garbled page title candidate %r (repeated-letter runs: tokens=%d)",
            raw,
            run3_tokens,
        )
        return True

    return False


def _matches_running_part_name(cleaned: str, part_names_lower: set[str]) -> bool:
    low = cleaned.lower().rstrip(".:")
    if low in part_names_lower:
        return True
    for pname in part_names_lower:
        if not pname:
            continue
        if low.startswith(pname + " "):
            tail = low[len(pname) :].strip().rstrip(".:")
            if _RUNNING_PART_QUALIFIER_RE.match(tail):
                return True
    return False


def matches_running_part_name(text: str, part_names_lower: Iterable[str]) -> bool:
    """Return True when ``text`` matches a part name (optionally with a running-header qualifier)."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return False
    part_set = {
        str(p).strip().lower().rstrip(".:")
        for p in part_names_lower
        if p and str(p).strip()
    }
    if not part_set:
        return False
    return _matches_running_part_name(cleaned, part_set)


def validate_section_title_with_reason(
    text: str,
    *,
    part_names_lower: Iterable[str] = (),
) -> tuple[bool, str]:
    """Validate whether an OCR line represents a genuine primary piece/section heading."""
    raw = (text or "").strip()
    if not raw:
        return (False, "empty")
    if is_garbled_page_title(raw):
        return (False, "garbled")

    cleaned = re.sub(r"\s+", " ", raw).strip()
    if not cleaned:
        return (False, "empty")
    if len(cleaned) > 110:
        return (False, "too-long")

    alpha_count = sum(1 for ch in cleaned if ch.isalpha())
    if alpha_count < 3:
        return (False, "too-few-alpha")

    if cleaned.startswith("(") and cleaned.endswith(")"):
        return (False, "parenthesized-subtitle")

    if _TITLE_BOILERPLATE_RE.search(cleaned):
        return (False, "boilerplate")
    if _CATALOG_CODE_RE.match(cleaned):
        return (False, "catalog-code")

    folded = fold_accents(cleaned)
    if _EDITION_PLATE_RE.match(folded):
        return (False, "edition-plate")
    if _CREDIT_LINE_RE.match(cleaned):
        return (False, "credit")
    if _NON_TITLE_CUE_RE.match(cleaned):
        return (False, "cue")

    is_numbered = bool(_NUMBERED_PREFIX_RE.match(cleaned))

    if not is_numbered:
        if parse_tempo_text(cleaned) is not None:
            return (False, "tempo")
        if parse_expression_tokens(cleaned, include_techniques=True):
            return (False, "expression")

    if matches_running_part_name(cleaned, part_names_lower):
        return (False, "running-part")

    if (
        not is_numbered
        and len(cleaned.split()) <= 4
        and not _FORM_TITLE_WORDS_RE.search(folded)
        and is_recognized_instrument_label(cleaned)
    ):
        return (False, "instrument")

    return (True, "valid")


def is_valid_section_title(
    text: str,
    *,
    part_names_lower: Iterable[str] = (),
) -> bool:
    """Validate whether an OCR line represents a genuine primary piece/section heading."""
    return validate_section_title_with_reason(text, part_names_lower=part_names_lower)[0]


def _merge_title_ocr_boxes(
    boxes: Sequence[Any],
    txts: Sequence[str],
) -> list[tuple[float, float, float, float, str]]:
    """Merge horizontally adjacent OCR fragments on the same title line."""
    items: list[tuple[float, float, float, float, str]] = []
    for box, text in zip(boxes, txts, strict=False):
        clean_t = str(text).strip()
        if not clean_t:
            continue
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        items.append((min(xs), min(ys), max(xs), max(ys), clean_t))

    merged: list[list[Any]] = []
    for left, top, right, bottom, text in sorted(items, key=lambda it: (it[0], it[1])):
        cur_h = max(1.0, bottom - top)
        for prev in merged:
            prev_h = max(1.0, prev[3] - prev[1])
            y_overlap = min(prev[3], bottom) - max(prev[1], top)
            x_gap = left - prev[2]
            min_h = min(prev_h, cur_h)
            max_h = max(prev_h, cur_h)
            if y_overlap > 0.45 * min_h and -0.35 * min_h <= x_gap <= 1.5 * max_h:
                prev[0] = min(prev[0], left)
                prev[1] = min(prev[1], top)
                prev[2] = max(prev[2], right)
                prev[3] = max(prev[3], bottom)
                prev[4] = f"{prev[4]} {text}"
                break
        else:
            merged.append([left, top, right, bottom, text])

    return sorted(
        ((float(m[0]), float(m[1]), float(m[2]), float(m[3]), str(m[4])) for m in merged),
        key=lambda item: (item[1], item[0]),
    )


def _should_scan_inter_system_gap(
    gap_px: float,
    min_gap: float,
    median_gap: float,
    avg_h: float,
    *,
    has_structural_boundary: bool,
) -> bool:
    """Return True when an inter-system gap is wide enough or structurally bounded to host a new piece title."""
    del median_gap  # Kept in signature for caller symmetry/diagnostics
    if gap_px >= max(1.9 * avg_h, 1.28 * min_gap):
        return True
    return bool(has_structural_boundary and gap_px >= 1.35 * avg_h)


def _run_band_title_ocr(
    img: np.ndarray,
    y_top: int,
    y_bot: int,
    *,
    sys_min_x: float = 0.0,
    sys_max_x: float = 0.0,
    exclude_boxes: Sequence[tuple[float, float, float, float]] = (),
    ocr_reader: Any = None,
    ocr_dir: Path | None = None,
    ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
    source_name: str = "",
) -> _BandOcrResult | None:
    """Run RapidOCR once on vertical band ``[y_top, y_bot)`` and return merged page-coordinate boxes."""
    h_px, w_px = img.shape[:2]
    y0 = max(0, int(y_top))
    y1 = min(h_px, int(y_bot))
    band_h = y1 - y0
    if band_h < 20 or w_px < 40:
        log.debug(
            "Section OCR skipped on %s (y=%d..%d): band too small (%dx%d)",
            source_name or "image",
            y0,
            y1,
            w_px,
            band_h,
        )
        return None

    has_sys_span = sys_max_x > sys_min_x + 20.0
    x_left_bound = float(sys_min_x) if has_sys_span else 0.0
    x_right_bound = float(sys_max_x) if has_sys_span else float(w_px)
    sys_w = max(40.0, x_right_bound - x_left_bound)
    sys_cx = 0.5 * (x_left_bound + x_right_bound)

    if ocr_runner is None:
        # On System 0 (y0 == 0), widen only the left pre-check edge to x=0 so indented System-1
        # opening movement headings are not skipped; right-aligned credits are filtered downstream.
        ix0 = 0 if y0 == 0 else max(0, int(x_left_bound))
        ix1 = min(w_px, int(x_right_bound))
        sub = img[y0:y1, ix0:ix1] if ix1 > ix0 else img[y0:y1, :]
        gray_sub = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub
        if int((gray_sub < 210).sum()) < 60:
            log.debug(
                "Section OCR skipped on %s (y=%d..%d, x=%d..%d): blank ink pre-check",
                source_name or "image",
                y0,
                y1,
                ix0,
                ix1,
            )
            return None

    crop = img[y0:y1, :]
    pad_y = 20
    pad_val: Any = 255 if crop.ndim == 2 else (255,) * crop.shape[2]
    padded = cv2.copyMakeBorder(crop, pad_y, pad_y, 0, 0, cv2.BORDER_CONSTANT, value=pad_val)

    t0 = time.monotonic()
    boxes_raw, txts_raw = run_rapidocr_on_crop(
        padded,
        ocr_reader=ocr_reader,
        ocr_dir=ocr_dir,
        ocr_runner=ocr_runner,
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    log.debug(
        "Section OCR on %s (y=%d..%d) completed in %.1f ms with %d raw box(es)",
        source_name or "image",
        y0,
        y1,
        elapsed_ms,
        len(boxes_raw) if boxes_raw else 0,
    )
    if not boxes_raw or not txts_raw:
        return None

    # Shift padded Y coordinates back into band-local coordinates (same frame expected by overlaps_excluded_box)
    adj_boxes: list[list[list[float]]] = []
    adj_txts: list[str] = []
    for box, txt in zip(boxes_raw, txts_raw, strict=False):
        shifted = [[float(pt[0]), float(pt[1]) - pad_y] for pt in box]
        if exclude_boxes and overlaps_excluded_box(shifted, y0, exclude_boxes):
            log.debug(
                "Section OCR on %s (y=%d..%d): excluded box %r (overlap)",
                source_name or "image",
                y0,
                y1,
                str(txt).strip(),
            )
            continue
        adj_boxes.append(shifted)
        adj_txts.append(str(txt))

    if not adj_boxes:
        return None

    merged_local = _merge_title_ocr_boxes(adj_boxes, adj_txts)
    merged_page = [
        (float(left), float(y0 + top), float(right), float(y0 + bottom), raw_txt)
        for left, top, right, bottom, raw_txt in merged_local
    ]
    return _BandOcrResult(
        merged_page_boxes=merged_page,
        y0=y0,
        y1=y1,
        x_left_bound=x_left_bound,
        x_right_bound=x_right_bound,
        sys_w=sys_w,
        sys_cx=sys_cx,
    )


def _select_centered_section_heading(
    merged_page_boxes: Sequence[tuple[float, float, float, float, str]],
    *,
    y0: int,
    y1: int,
    sys_w: float,
    sys_cx: float,
    avg_h: float,
    part_names_lower: Iterable[str],
    source_name: str,
) -> SectionHeading | None:
    """Select the highest-scoring centered primary section heading from page-coordinate OCR boxes."""
    if not merged_page_boxes:
        return None
    band_h = y1 - y0
    min_font_h = max(16.0, 0.24 * float(avg_h))
    max_center_offset = 0.18 * sys_w
    eff_max_h = max([b - t for _l, t, _r, b, _txt in merged_page_boxes] + [1.0])
    src = source_name or "image"

    candidates: list[SectionHeading] = []
    for left, page_top, right, page_bot, raw_txt in merged_page_boxes:
        box_h = float(page_bot - page_top)
        if box_h < min_font_h:
            log.debug(
                "Section candidate rejected on %s (y=%d..%d) %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=height (< %.1f)",
                src,
                y0,
                y1,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
                min_font_h,
            )
            continue
        # Reject notehead/fermata bleed hugging the previous staff or top of the target staff
        if y0 > 0 and band_h > 2.2 * float(avg_h) and page_top < float(y0) + 0.08 * float(avg_h):
            log.debug(
                "Section candidate rejected on %s (y=%d..%d) %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=edge-bleed-top",
                src,
                y0,
                y1,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
            )
            continue
        if y0 > 0 and page_bot > float(y1) - 0.10 * float(avg_h):
            log.debug(
                "Section candidate rejected on %s (y=%d..%d) %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=edge-bleed-bot",
                src,
                y0,
                y1,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
            )
            continue

        cx = 0.5 * float(left + right)
        center_offset = abs(cx - sys_cx)
        if center_offset > max_center_offset:
            log.debug(
                "Section candidate rejected on %s (y=%d..%d) %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=centering (offset=%.1f > %.1f)",
                src,
                y0,
                y1,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
                center_offset,
                max_center_offset,
            )
            continue

        cleaned = re.sub(r"\s+", " ", raw_txt).strip()
        is_valid, reason = validate_section_title_with_reason(cleaned, part_names_lower=part_names_lower)
        if not is_valid:
            log.debug(
                "Section candidate rejected on %s (y=%d..%d) %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=%s",
                src,
                y0,
                y1,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
                reason,
            )
            continue

        height_score = box_h / eff_max_h
        center_score = max(0.0, 1.0 - center_offset / (0.5 * sys_w))
        numbered_bonus = 0.20 if _NUMBERED_PREFIX_RE.match(cleaned) else 0.0
        alpha_chars = [c for c in cleaned if c.isalpha()]
        upper_ratio = (
            sum(1 for c in alpha_chars if c.isupper()) / float(len(alpha_chars))
            if alpha_chars
            else 0.0
        )
        upper_bonus = 0.15 if upper_ratio >= 0.70 else 0.0
        total_score = 0.55 * height_score + 0.45 * center_score + numbered_bonus + upper_bonus

        candidates.append(
            SectionHeading(
                title=cleaned,
                raw_ocr=raw_txt,
                x_left=float(left),
                x_right=float(right),
                y_top=float(page_top),
                y_bottom=float(page_bot),
                score=total_score,
            )
        )

    if not candidates:
        log.debug(
            "Section OCR on %s (y=%d..%d): no centered primary title found among %d box(es)",
            src,
            y0,
            y1,
            len(merged_page_boxes),
        )
        return None

    best = max(candidates, key=lambda c: (c.score, -c.y_top))
    log.info(
        "Section OCR on %s (y=%d..%d) detected heading %r (score=%.2f, h=%.1f)",
        src,
        y0,
        y1,
        best.title,
        best.score,
        best.y_bottom - best.y_top,
    )
    return best


def extract_section_title_in_band(
    img: np.ndarray,
    y_top: int,
    y_bot: int,
    *,
    sys_min_x: float = 0.0,
    sys_max_x: float = 0.0,
    avg_h: float = 60.0,
    part_names_lower: Iterable[str] = (),
    exclude_boxes: Sequence[tuple[float, float, float, float]] = (),
    ocr_reader: Any = None,
    ocr_dir: Path | None = None,
    ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
    source_name: str = "",
) -> SectionHeading | None:
    """Scan vertical band ``[y_top, y_bot)`` for a centered primary section/piece heading."""
    band_ocr = _run_band_title_ocr(
        img,
        y_top,
        y_bot,
        sys_min_x=sys_min_x,
        sys_max_x=sys_max_x,
        exclude_boxes=exclude_boxes,
        ocr_reader=ocr_reader,
        ocr_dir=ocr_dir,
        ocr_runner=ocr_runner,
        source_name=source_name,
    )
    if band_ocr is None:
        return None
    best = _select_centered_section_heading(
        band_ocr.merged_page_boxes,
        y0=band_ocr.y0,
        y1=band_ocr.y1,
        sys_w=band_ocr.sys_w,
        sys_cx=band_ocr.sys_cx,
        avg_h=avg_h,
        part_names_lower=part_names_lower,
        source_name=source_name,
    )
    if (
        ocr_runner is None
        and best is not None
        and not _NUMBERED_PREFIX_RE.match(best.title)
        and (y_bot - y_top) > 2.5 * max(16.0, best.y_bottom - best.y_top)
    ):
        box_h = max(16.0, best.y_bottom - best.y_top)
        ref_y_top = max(band_ocr.y0, int(best.y_top - 0.45 * box_h))
        ref_y_bot = min(band_ocr.y1, int(best.y_bottom + 0.45 * box_h))
        if ref_y_bot > ref_y_top:
            refined_ocr = _run_band_title_ocr(
                img,
                ref_y_top,
                ref_y_bot,
                sys_min_x=sys_min_x,
                sys_max_x=sys_max_x,
                exclude_boxes=exclude_boxes,
                ocr_reader=ocr_reader,
                ocr_dir=ocr_dir,
                ocr_runner=None,
                source_name=source_name,
            )
            if refined_ocr is not None:
                refined = _select_centered_section_heading(
                    refined_ocr.merged_page_boxes,
                    y0=refined_ocr.y0,
                    y1=refined_ocr.y1,
                    sys_w=refined_ocr.sys_w,
                    sys_cx=refined_ocr.sys_cx,
                    avg_h=avg_h,
                    part_names_lower=part_names_lower,
                    source_name=source_name,
                )
                if refined is not None and (
                    _NUMBERED_PREFIX_RE.match(refined.title)
                    or (
                        len(refined.title) > len(best.title)
                        and best.title.casefold() in refined.title.casefold()
                    )
                ):
                    log.debug(
                        "Section OCR tight-line refinement on %s (y=%d..%d): %r -> %r",
                        source_name or "<image>",
                        ref_y_top,
                        ref_y_bot,
                        best.title,
                        refined.title,
                    )
                    return refined
    return best


def apply_section_heading(
    root: ET.Element,
    title: str,
    *,
    measure_index: int,
) -> bool:
    """Inject a centered-style bold section heading ``<direction>`` into the first part at ``measure_index``."""
    clean_title = (title or "").strip()
    if not clean_title:
        return False
    first_part = root.find("part")
    if first_part is None:
        return False
    measures = first_part.findall("measure")
    if measure_index < 0 or measure_index >= len(measures):
        return False
    measure = measures[measure_index]
    if has_section_heading(measure):
        return False

    direction = ET.Element("direction", {"placement": "above"})
    dt = ET.SubElement(direction, "direction-type")
    words = ET.SubElement(dt, "words", {"font-weight": "bold", "font-size": "14"})
    words.text = clean_title

    insert_pos = 0
    for idx, child in enumerate(list(measure)):
        if child.tag in ("print", "attributes"):
            insert_pos = idx + 1
        else:
            break
    measure.insert(insert_pos, direction)
    log.info(
        "Injected section heading %r into %s measure %s",
        clean_title,
        first_part.get("id", "P1"),
        measure.get("number", str(measure_index + 1)),
    )
    return True


def _partition_measures_by_system(measures: Sequence[ET.Element]) -> list[list[int]]:
    if not measures:
        return []
    systems: list[list[int]] = [[0]]
    for mi in range(1, len(measures)):
        pr = measures[mi].find("print")
        if pr is not None and pr.get("new-system") == "yes":
            systems.append([mi])
        else:
            systems[-1].append(mi)
    return systems


def _is_structural_system_boundary(measures: Sequence[ET.Element], measure_idx: int) -> bool:
    if measure_idx <= 0 or measure_idx >= len(measures):
        return False
    cur_m = measures[measure_idx]
    if cur_m.find("./attributes/key") is not None or cur_m.find("./attributes/time") is not None:
        return True
    prev_m = measures[measure_idx - 1]
    for bl in prev_m.findall("barline"):
        if bl.find("repeat") is not None:
            return True
        style = (bl.findtext("bar-style") or "").strip().lower()
        if style in SECTION_BAR_STYLES:
            return True
    return False


def _norm_title_for_match(text: str) -> str:
    """Normalize title text for fuzzy matching (accent-folded lowercase alphanumerics)."""
    folded = fold_accents(text).lower()
    stripped = re.sub(r"[^a-z0-9]+", " ", folded)
    return re.sub(r"\s+", " ", stripped).strip()


def _match_work_title_boxes(
    merged_page_boxes: Sequence[tuple[float, float, float, float, str]],
    work_title: str,
) -> list[int]:
    """Return indices of merged OCR boxes that match ``work_title``."""
    norm_wt = _norm_title_for_match(work_title)
    if not norm_wt:
        return []
    matched: list[int] = []
    for idx, (_left, _top, _right, _bot, raw_txt) in enumerate(merged_page_boxes):
        norm_cand = _norm_title_for_match(raw_txt)
        if not norm_cand:
            continue
        if norm_cand == norm_wt:
            matched.append(idx)
            continue
        if SequenceMatcher(None, norm_cand, norm_wt).ratio() >= 0.72:
            matched.append(idx)
            continue
        if len(norm_wt) >= 3 and f" {norm_wt} " in f" {norm_cand} ":
            matched.append(idx)
            continue
        if len(norm_cand) >= 4 and len(norm_cand) >= 0.55 * len(norm_wt) and f" {norm_cand} " in f" {norm_wt} ":
            matched.append(idx)
    return matched


def _is_opening_movement_heading(cleaned: str, *, work_title: str) -> tuple[bool, str]:
    """Return ``(accepted, reason)`` for whether ``cleaned`` qualifies as a System-0 opening movement heading.

    Fail-closed policy: unnumbered candidates with tempo/character qualifiers (for example
    ``"Valse lente"``, ``"Alla Polacca"``, ``"Mouvement de Menuet"``, ``"Rondo alla Turca"``,
    or ``"Sarabande. Grave"``) and date lines (such as ``"March 1923"``) are intentionally
    excluded unless explicitly numbered.
    """
    if len(cleaned) > 60 or len(cleaned.split()) > 7:
        return (False, "too-long-movement")

    is_prefixed = bool(_MOVEMENT_PREFIX_RE.match(cleaned))
    work_is_numbered = bool(_NUMBERED_PREFIX_RE.match((work_title or "").strip()))
    if is_prefixed:
        if work_is_numbered and _NUMBERED_PREFIX_RE.match(cleaned):
            return (False, "numbered-under-numbered-work")
        return (True, "movement-prefix")

    folded = fold_accents(cleaned)
    if _DATE_LINE_RE.search(folded):
        return (False, "date-line")
    if _DANCE_TEMPO_QUALIFIER_RE.search(folded):
        return (False, "tempo-qualifier")
    if _MOVEMENT_HEADING_ANCHORED_RE.match(folded):
        return (True, "movement-lexicon")
    return (False, "not-movement-heading")


def _select_system0_movement_heading(
    merged_page_boxes: Sequence[tuple[float, float, float, float, str]],
    *,
    work_title: str,
    y1: int,
    x_left_bound: float,
    sys_w: float,
    sys_cx: float,
    page_left_x: float,
    n_systems: int,
    avg_h: float,
    part_names_lower: Iterable[str],
    source_name: str,
) -> SectionHeading | None:
    """Select an opening movement heading situated below the matched ``work_title`` box on System 0."""
    src = source_name or "image"
    matched_idxs = _match_work_title_boxes(merged_page_boxes, work_title)
    if not matched_idxs:
        log.debug(
            "System-0 movement scan on %s skipped for work %r: reason=work-title-box-missing (%d box(es))",
            src,
            work_title,
            len(merged_page_boxes),
        )
        return None

    matched_set = set(matched_idxs)
    matched_rects = [merged_page_boxes[i][:4] for i in matched_idxs]
    work_y_bot = max(float(merged_page_boxes[i][3]) for i in matched_idxs)
    left_min_x = (
        x_left_bound - 0.22 * sys_w
        if n_systems == 1
        else min(page_left_x, x_left_bound) - 0.10 * sys_w
    )
    eff_max_h = max([b - t for _l, t, _r, b, _txt in merged_page_boxes] + [1.0])

    candidates: list[SectionHeading] = []
    for idx, (left, page_top, right, page_bot, raw_txt) in enumerate(merged_page_boxes):
        box_h = float(page_bot - page_top)
        if idx in matched_set or any(
            min(right, mr) > max(left, ml) and min(page_bot, mb) > max(page_top, mt)
            for ml, mt, mr, mb in matched_rects
        ):
            log.debug(
                "System-0 movement candidate rejected on %s %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=matches-work-title",
                src,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
            )
            continue

        if page_top < work_y_bot - 0.15 * box_h:
            log.debug(
                "System-0 movement candidate rejected on %s %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=above-work-title (work_y_bot=%.1f)",
                src,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
                work_y_bot,
            )
            continue

        cx = 0.5 * float(left + right)
        center_offset = abs(cx - sys_cx)
        is_centered = center_offset <= 0.18 * sys_w
        if cx > sys_cx + 0.18 * sys_w:
            log.debug(
                "System-0 movement candidate rejected on %s %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=alignment-right (cx=%.1f > %.1f)",
                src,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
                cx,
                sys_cx + 0.18 * sys_w,
            )
            continue
        if not is_centered and left < left_min_x:
            log.debug(
                "System-0 movement candidate rejected on %s %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=alignment-margin (left=%.1f < %.1f)",
                src,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
                left,
                left_min_x,
            )
            continue

        min_h = max(16.0, 0.24 * float(avg_h)) if is_centered else max(22.0, 0.50 * float(avg_h))
        if box_h < min_h:
            log.debug(
                "System-0 movement candidate rejected on %s %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=height (< %.1f)",
                src,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
                min_h,
            )
            continue

        cleaned = re.sub(r"\s+", " ", raw_txt).strip()
        is_valid, reason = validate_section_title_with_reason(cleaned, part_names_lower=part_names_lower)
        if not is_valid:
            log.debug(
                "System-0 movement candidate rejected on %s %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=%s",
                src,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
                reason,
            )
            continue

        is_mvt, mvt_reason = _is_opening_movement_heading(cleaned, work_title=work_title)
        if not is_mvt:
            log.debug(
                "System-0 movement candidate rejected on %s %r "
                "[x=%.0f..%.0f, y=%.0f..%.0f, h=%.1f]: reason=%s",
                src,
                raw_txt,
                left,
                right,
                page_top,
                page_bot,
                box_h,
                mvt_reason,
            )
            continue

        pos_score = min(1.0, max(0.0, (page_top - work_y_bot) / max(1.0, float(y1) - work_y_bot)))
        height_score = box_h / eff_max_h
        align_score = 1.0 if is_centered else 0.7
        score = 0.50 * height_score + 0.35 * pos_score + 0.15 * align_score
        candidates.append(
            SectionHeading(
                title=cleaned,
                raw_ocr=raw_txt,
                x_left=float(left),
                x_right=float(right),
                y_top=float(page_top),
                y_bottom=float(page_bot),
                score=score,
            )
        )

    if not candidates:
        log.debug(
            "System-0 movement scan on %s under work %r: no movement heading found among %d box(es)",
            src,
            work_title,
            len(merged_page_boxes),
        )
        return None

    best = max(candidates, key=lambda c: (c.score, c.y_top, c.y_bottom - c.y_top, -c.x_left))
    log.info(
        "System-0 movement scan on %s under work %r detected heading %r (score=%.2f, h=%.1f, y=%.0f..%.0f)",
        src,
        work_title,
        best.title,
        best.score,
        best.y_bottom - best.y_top,
        best.y_top,
        best.y_bottom,
    )
    return best


def _process_system0_titles(
    img: np.ndarray,
    root: ET.Element,
    sys0_box: tuple[float, float, float, float],
    *,
    page_left_x: float,
    n_systems: int,
    avg_h: float,
    part_names_lower: set[str],
    exclude_boxes: Sequence[tuple[float, float, float, float]],
    ocr_reader: Any,
    ocr_dir: Path | None,
    ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None,
    source_name: str,
) -> None:
    """Repair garbled top title and detect an opening System-0 movement heading in a single OCR pass."""
    sx0, sx1, sy0, _sy1 = sys0_box
    sys0_ocr_ran = False
    sys0_ocr: _BandOcrResult | None = None

    def _ensure_sys0_ocr() -> _BandOcrResult | None:
        nonlocal sys0_ocr_ran, sys0_ocr
        if not sys0_ocr_ran:
            sys0_ocr_ran = True
            sys0_ocr = _run_band_title_ocr(
                img,
                0,
                max(0, int(sy0) - 4),
                sys_min_x=sx0,
                sys_max_x=sx1,
                exclude_boxes=exclude_boxes,
                ocr_reader=ocr_reader,
                ocr_dir=ocr_dir,
                ocr_runner=ocr_runner,
                source_name=source_name,
            )
        return sys0_ocr

    # Step 1: Garbled top title recovery
    title_el = root.find("./work/work-title")
    if title_el is None or not (title_el.text or "").strip():
        title_el = root.find("movement-title")
    if title_el is not None and (title_el.text or "").strip():
        cur_title = title_el.text.strip()
        if is_garbled_page_title(cur_title):
            band_ocr = _ensure_sys0_ocr()
            if band_ocr is not None:
                recovered = _select_centered_section_heading(
                    band_ocr.merged_page_boxes,
                    y0=band_ocr.y0,
                    y1=band_ocr.y1,
                    sys_w=band_ocr.sys_w,
                    sys_cx=band_ocr.sys_cx,
                    avg_h=avg_h,
                    part_names_lower=part_names_lower,
                    source_name=source_name,
                )
                if recovered is not None:
                    log.info(
                        "Replaced garbled top title %r with %r on %s",
                        cur_title,
                        recovered.title,
                        source_name or "image",
                    )
                    title_el.text = recovered.title

    # Step 2: Opening movement heading detection below a clean work-title when movement-title is empty
    wt_el = root.find("./work/work-title")
    wt_text = (wt_el.text or "").strip() if wt_el is not None else ""
    mt_el = root.find("movement-title")
    mt_text = (mt_el.text or "").strip() if mt_el is not None else ""
    if (
        wt_text
        and not is_garbled_page_title(wt_text)
        and is_valid_section_title(wt_text, part_names_lower=part_names_lower)
        and not mt_text
    ):
        band_ocr = _ensure_sys0_ocr()
        if band_ocr is not None:
            mvt_heading = _select_system0_movement_heading(
                band_ocr.merged_page_boxes,
                work_title=wt_text,
                y1=band_ocr.y1,
                x_left_bound=band_ocr.x_left_bound,
                sys_w=band_ocr.sys_w,
                sys_cx=band_ocr.sys_cx,
                page_left_x=page_left_x,
                n_systems=n_systems,
                avg_h=avg_h,
                part_names_lower=part_names_lower,
                source_name=source_name,
            )
            if mvt_heading is not None:
                _set_movement_title(root, mvt_heading.title)
                log.info(
                    "Set System-0 <movement-title> to %r under work %r on %s",
                    mvt_heading.title,
                    wt_text,
                    source_name or "image",
                )


def detect_and_apply_page_sections(
    img: np.ndarray,
    root: ET.Element,
    sys_boxes: Sequence[tuple[float, float, float, float]],
    *,
    avg_h: float = 60.0,
    part_names_lower: Iterable[str] = (),
    boxed_rehearsals_by_sys: Sequence[Sequence[Any]] = (),
    exclude_boxes_by_sys: Sequence[Sequence[tuple[float, float, float, float]]] = (),
    ocr_reader: Any = None,
    ocr_dir: Path | None = None,
    ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
    source_name: str = "",
) -> list[int]:
    """Detect mid-page section/piece headings (and repair/enrich System-0 titles) on a single MusicXML page."""
    if not sys_boxes:
        return []
    first_part = root.find("part")
    if first_part is None:
        return []
    measures = first_part.findall("measure")
    systems = _partition_measures_by_system(measures)
    if not systems:
        return []

    part_set = {str(p).strip().lower() for p in part_names_lower if p and str(p).strip()}
    page_left_x = min(float(b[0]) for b in sys_boxes)
    n_sys = min(len(sys_boxes), len(systems))

    # System-0 single-pass title handling (garbled recovery + opening movement heading detection)
    top_excludes: list[tuple[float, float, float, float]] = []
    if exclude_boxes_by_sys and len(exclude_boxes_by_sys) > 0:
        top_excludes.extend(exclude_boxes_by_sys[0])
    elif boxed_rehearsals_by_sys and len(boxed_rehearsals_by_sys) > 0:
        for pr in boxed_rehearsals_by_sys[0]:
            top_excludes.append((float(pr.x_left), float(pr.y_top), float(pr.x_right), float(pr.y_bottom)))

    _process_system0_titles(
        img,
        root,
        sys_boxes[0],
        page_left_x=page_left_x,
        n_systems=n_sys,
        avg_h=avg_h,
        part_names_lower=part_set,
        exclude_boxes=top_excludes,
        ocr_reader=ocr_reader,
        ocr_dir=ocr_dir,
        ocr_runner=ocr_runner,
        source_name=source_name,
    )

    if n_sys < 2:
        return []

    gaps = [float(sys_boxes[i][2]) - float(sys_boxes[i - 1][3]) for i in range(1, len(sys_boxes))]
    min_gap = min(gaps) if gaps else 0.0
    median_gap = float(np.median(gaps)) if gaps else 0.0

    section_sys_indices: list[int] = []
    for s_idx in range(1, n_sys):
        sx0, sx1, sy0, _sy1 = sys_boxes[s_idx]
        prev_bot = float(sys_boxes[s_idx - 1][3])
        gap_px = float(sy0) - prev_bot
        sys_first_m = systems[s_idx][0]
        is_boundary = _is_structural_system_boundary(measures, sys_first_m)
        if not _should_scan_inter_system_gap(
            gap_px,
            min_gap,
            median_gap,
            avg_h,
            has_structural_boundary=is_boundary,
        ):
            continue

        excludes: list[tuple[float, float, float, float]] = []
        if s_idx < len(exclude_boxes_by_sys):
            excludes.extend(exclude_boxes_by_sys[s_idx])
        elif s_idx < len(boxed_rehearsals_by_sys):
            for pr in boxed_rehearsals_by_sys[s_idx]:
                excludes.append((float(pr.x_left), float(pr.y_top), float(pr.x_right), float(pr.y_bottom)))

        if gap_px >= 2.2 * float(avg_h):
            top_pad = max(4, int(round(0.08 * float(avg_h))))
            bot_pad = max(4, int(round(0.25 * float(avg_h))))
            min_band_h = max(24, int(round(1.35 * float(avg_h))))
            if (int(sy0) - bot_pad) - (int(prev_bot) + top_pad) < min_band_h:
                top_pad = 4
                bot_pad = 4
        else:
            top_pad = 4
            bot_pad = 4

        heading = extract_section_title_in_band(
            img,
            int(prev_bot) + top_pad,
            int(sy0) - bot_pad,
            sys_min_x=sx0,
            sys_max_x=sx1,
            avg_h=avg_h,
            part_names_lower=part_set,
            exclude_boxes=excludes,
            ocr_reader=ocr_reader,
            ocr_dir=ocr_dir,
            ocr_runner=ocr_runner,
            source_name=source_name,
        )
        if heading is None:
            continue

        if apply_section_heading(root, heading.title, measure_index=sys_first_m):
            section_sys_indices.append(s_idx)

    return section_sys_indices
