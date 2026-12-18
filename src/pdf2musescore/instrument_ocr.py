"""RapidOCR extraction of header and left-margin instrument labels."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from musicxml_instruments.normalize import HEADER_NON_INSTRUMENT_RE

from .instrument_names import (
    abbreviate_instrument_name,
    clean_instrument_label,
    expand_abbreviated_name,
    is_recognized_instrument_label,
    looks_abbreviated_label,
)
from .ocr import run_rapidocr_on_crop

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class InstrumentLabel:
    """Normalized instrument name and score-part abbreviation for a staff."""

    full_name: str
    abbreviation: str
    raw_ocr: str = ""
    is_fallback: bool = False
    is_abbreviated_source: bool = False


_BOILERPLATE_TOKENS: tuple[str, ...] = (
    "full score",
    "conductor",
    "copyright",
    "all rights reserved",
    "printed in",
    "montfortstraat",
    "beriato",
    "concert pitch",
    "transposed score",
)


def _label_from_cleaned_text(cleaned: str, raw_joined: str) -> InstrumentLabel:
    if looks_abbreviated_label(cleaned):
        expanded = expand_abbreviated_name(cleaned)
        abbr = abbreviate_instrument_name(expanded)
        return InstrumentLabel(
            full_name=expanded,
            abbreviation=abbr,
            raw_ocr=raw_joined,
            is_fallback=False,
            is_abbreviated_source=True,
        )
    abbr = abbreviate_instrument_name(cleaned)
    return InstrumentLabel(
        full_name=cleaned,
        abbreviation=abbr,
        raw_ocr=raw_joined,
        is_fallback=False,
        is_abbreviated_source=False,
    )


def extract_header_instrument_label(
    png_path: Path,
    top_y: float,
    *,
    ocr_reader: Any = None,
    ocr_dir: Path | None = None,
    ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
) -> InstrumentLabel | None:
    """Scan the header region above ``top_y`` on ``png_path`` for a single-part instrument label."""
    if top_y < 25:
        return None
    img = cv2.imread(str(png_path))
    if img is None:
        log.warning("Could not read %s for header instrument OCR", png_path)
        return None

    h_px, w_px = img.shape[:2]
    crop_h = max(1, min(int(top_y), h_px))
    header = img[:crop_h, :]
    boxes_raw, txts_raw = run_rapidocr_on_crop(
        header, ocr_reader=ocr_reader, ocr_dir=ocr_dir, ocr_runner=ocr_runner
    )

    candidates: list[tuple[tuple[int, int, float, int], InstrumentLabel]] = []
    for box, text in zip(boxes_raw, txts_raw, strict=False):
        raw_t = str(text).strip()
        if not raw_t or "=" in raw_t:
            continue
        low = raw_t.lower()
        if any(tok in low for tok in _BOILERPLATE_TOKENS):
            continue
        if HEADER_NON_INSTRUMENT_RE.search(raw_t):
            continue
        cleaned = clean_instrument_label(raw_t)
        words = cleaned.split()
        if not words or len(words) > 5:
            continue
        if not is_recognized_instrument_label(cleaned):
            continue
        cx = float(sum(float(pt[0]) for pt in box)) / max(1, len(box))
        cy = float(sum(float(pt[1]) for pt in box)) / max(1, len(box))
        is_left = 1 if (w_px > 0 and cx / float(w_px) < 0.45) else 0
        lbl = _label_from_cleaned_text(cleaned, raw_t)
        score = (is_left, -len(words), cy, -len(lbl.full_name))
        candidates.append((score, lbl))

    if not candidates:
        log.debug(
            "Header instrument OCR on %s (y<%.1f): no written instrument label found",
            Path(png_path).name,
            top_y,
        )
        return None

    best_lbl = max(candidates, key=lambda item: item[0])[1]
    log.info(
        "Header instrument OCR on %s detected %r (abbr=%r, raw=%r)",
        Path(png_path).name,
        best_lbl.full_name,
        best_lbl.abbreviation,
        best_lbl.raw_ocr,
    )
    return best_lbl


def extract_instrument_labels(
    png_path: Path,
    staff_cys: Sequence[float],
    crop_x: int,
    median_gap: float,
    y_lo: float,
    y_hi: float,
    *,
    ocr_reader: Any = None,
    ocr_dir: Path | None = None,
    ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
) -> list[InstrumentLabel]:
    """Run left-margin OCR on ``png_path`` and map labels cleanly to each staff."""
    if not staff_cys:
        return []

    fallbacks = [
        InstrumentLabel(full_name=f"Part {i + 1}", abbreviation=f"P{i + 1}", is_fallback=True)
        for i in range(len(staff_cys))
    ]

    img = cv2.imread(str(png_path))
    if img is None:
        log.warning("Could not read %s for instrument OCR; using fallback part names", png_path)
        return fallbacks

    safe_crop_x = max(1, min(int(crop_x), img.shape[1]))
    margin = img[:, :safe_crop_x]
    log.info(
        "Running left-margin OCR on %s (0..%d px, median_gap=%.1f px)",
        Path(png_path).name,
        safe_crop_x,
        median_gap,
    )

    boxes_raw, txts_raw = run_rapidocr_on_crop(
        margin, ocr_reader=ocr_reader, ocr_dir=ocr_dir, ocr_runner=ocr_runner
    )

    assigned: list[list[tuple[float, str]]] = [[] for _ in staff_cys]
    for box, text in zip(boxes_raw, txts_raw, strict=False):
        clean_t = str(text).strip()
        if not clean_t:
            continue
        cy = float(sum(float(pt[1]) for pt in box)) / max(1, len(box))
        if cy < y_lo or cy > y_hi:
            log.debug("OCR skip outside Y band (y=%.1f): %r", cy, clean_t)
            continue
        if clean_t.isdigit() and (len(clean_t) == 1 or int(clean_t) > 12):
            log.debug("OCR skip numeric stray (y=%.1f): %r", cy, clean_t)
            continue
        low = clean_t.lower()
        if any(tok in low for tok in _BOILERPLATE_TOKENS):
            log.debug("OCR skip boilerplate (y=%.1f): %r", cy, clean_t)
            continue

        dists = [abs(cy - scy) for scy in staff_cys]
        best_idx = int(np.argmin(dists))
        dist = dists[best_idx]
        if dist <= 0.65 * max(1.0, float(median_gap)):
            assigned[best_idx].append((cy, clean_t))
        else:
            log.debug("OCR skip unmatched (y=%.1f, min_dist=%.1f): %r", cy, dist, clean_t)

    labels: list[InstrumentLabel] = []
    missing = 0
    for idx, items in enumerate(assigned):
        if not items:
            missing += 1
            lbl = fallbacks[idx]
            labels.append(lbl)
            log.debug(
                "  staff[%02d] (cy=%.1f): <NONE> -> fallback %r / %r",
                idx,
                staff_cys[idx],
                lbl.full_name,
                lbl.abbreviation,
            )
            continue
        items_sorted = sorted(items, key=lambda x: x[0])
        parts_txt = [clean_instrument_label(t) for _, t in items_sorted]
        combined = parts_txt[0]
        for nxt in parts_txt[1:]:
            if nxt.startswith("(") or combined.lower() in ("mallet", "mall."):
                combined = f"{combined} {nxt}"
            else:
                combined = f"{combined} / {nxt}"
        raw_joined = " | ".join(t for _, t in items_sorted)
        lbl = _label_from_cleaned_text(combined, raw_joined)
        labels.append(lbl)
        log.debug(
            "  staff[%02d] (cy=%.1f): raw=%r -> full=%r | abbr=%r%s",
            idx,
            staff_cys[idx],
            raw_joined,
            lbl.full_name,
            lbl.abbreviation,
            " (expanded)" if lbl.is_abbreviated_source else "",
        )

    log.info("Instrument OCR summary: %d/%d matched (%d fallback)", len(labels) - missing, len(labels), missing)
    return labels
