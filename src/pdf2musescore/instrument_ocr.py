"""RapidOCR extraction of header and left-margin instrument labels."""

from __future__ import annotations

import logging
import math
import re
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

_MAX_MARGIN_TILE_HEIGHT = 1800
_MIN_TILE_OVERLAP = 160
_Y_CROP_PAD_PX = 24
_TILE_CLIP_CLEARANCE_PX = 8.0
_DEDUP_IOU_THRESHOLD = 0.30
_DEDUP_AXIS_OVERLAP_RATIO = 0.50


@dataclass(frozen=True)
class _TiledDetection:
    """OCR detection restored to full-page coordinates along with tile provenance."""

    tile_idx: int
    box: list[list[float]]
    text: str
    norm_text: str
    x0: float
    y0: float
    x1: float
    y1: float
    cy: float
    clearance: float


def _has_crop_ink(
    crop: np.ndarray,
    *,
    dark_threshold: int = 230,
    min_dark_pixels: int = 12,
) -> bool:
    """Return True when ``crop`` contains enough dark pixels to warrant OCR."""
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return int(np.count_nonzero(gray < dark_threshold)) >= min_dark_pixels


def _normalize_dedup_text(text: str) -> str:
    """Normalize OCR text for cross-tile duplicate matching."""
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()


def _build_margin_tiles(
    crop_y0: int,
    crop_y1: int,
    median_gap: float,
) -> tuple[list[tuple[int, int]], int]:
    """Split ``[crop_y0, crop_y1)`` into overlapping vertical tiles when taller than the cap."""
    if crop_y1 - crop_y0 <= _MAX_MARGIN_TILE_HEIGHT:
        return [(crop_y0, crop_y1)], 0
    # Overlap (>= max(160, 1.2 * median_gap)) exceeds any single-line instrument label height,
    # guaranteeing that every label clipped at an interior seam has an intact full copy in the
    # adjacent tile.
    overlap = max(_MIN_TILE_OVERLAP, int(round(1.2 * max(1.0, float(median_gap)))))
    overlap = min(overlap, _MAX_MARGIN_TILE_HEIGHT // 2)
    step = _MAX_MARGIN_TILE_HEIGHT - overlap
    tiles: list[tuple[int, int]] = []
    ty0 = crop_y0
    while True:
        ty1 = min(ty0 + _MAX_MARGIN_TILE_HEIGHT, crop_y1)
        tiles.append((ty0, ty1))
        if ty1 >= crop_y1:
            break
        ty0 += step
    return tiles, overlap


def _is_clipped_at_interior_seam(
    det: _TiledDetection,
    tiles: Sequence[tuple[int, int]],
) -> bool:
    """Return True when ``det`` touches an interior tile seam and lies wholly inside the neighbor tile."""
    if len(tiles) <= 1:
        return False
    ty0, ty1 = tiles[det.tile_idx]
    if det.tile_idx + 1 < len(tiles):
        next_ty0, next_ty1 = tiles[det.tile_idx + 1]
        if (
            (float(ty1) - det.y1) < _TILE_CLIP_CLEARANCE_PX
            and det.y0 >= float(next_ty0)
            and det.y1 <= float(next_ty1)
        ):
            return True
    if det.tile_idx > 0:
        prev_ty0, prev_ty1 = tiles[det.tile_idx - 1]
        if (
            (det.y0 - float(ty0)) < _TILE_CLIP_CLEARANCE_PX
            and det.y0 >= float(prev_ty0)
            and det.y1 <= float(prev_ty1)
        ):
            return True
    return False


def _are_cross_tile_duplicates(a: _TiledDetection, b: _TiledDetection) -> bool:
    """Return True when detections from different tiles refer to the same label."""
    if a.tile_idx == b.tile_idx:
        return False
    inter_w = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    inter_h = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return False
    w_a, h_a = max(0.0, a.x1 - a.x0), max(0.0, a.y1 - a.y0)
    w_b, h_b = max(0.0, b.x1 - b.x0), max(0.0, b.y1 - b.y0)
    union = (w_a * h_a) + (w_b * h_b) - inter_area
    if union > 0.0 and (inter_area / union) >= _DEDUP_IOU_THRESHOLD:
        return True
    min_h = min(h_a, h_b)
    min_w = min(w_a, w_b)
    return bool(
        min_h > 0.0
        and min_w > 0.0
        and inter_h >= _DEDUP_AXIS_OVERLAP_RATIO * min_h
        and inter_w >= _DEDUP_AXIS_OVERLAP_RATIO * min_w
        and a.norm_text
        and b.norm_text
        and (
            a.norm_text == b.norm_text
            or a.norm_text in b.norm_text
            or b.norm_text in a.norm_text
        )
    )


def _pick_preferred_detection(
    a: _TiledDetection,
    b: _TiledDetection,
    tiles: Sequence[tuple[int, int]],
) -> _TiledDetection:
    """Choose the preferred detection between two overlapping cross-tile duplicates."""
    a_unclipped = a.clearance >= _TILE_CLIP_CLEARANCE_PX
    b_unclipped = b.clearance >= _TILE_CLIP_CLEARANCE_PX
    if a_unclipped != b_unclipped:
        return a if a_unclipped else b
    if not a_unclipped and a.clearance != b.clearance:
        return a if a.clearance > b.clearance else b

    early, late = (a, b) if a.tile_idx < b.tile_idx else (b, a)
    mid_y = 0.5 * (float(tiles[early.tile_idx][1]) + float(tiles[late.tile_idx][0]))
    early_owns = early.cy <= mid_y
    late_owns = late.cy > mid_y
    if early_owns and not late_owns:
        return early
    if late_owns and not early_owns:
        return late

    len_a = len(clean_instrument_label(a.text))
    len_b = len(clean_instrument_label(b.text))
    if len_a != len_b:
        return a if len_a > len_b else b
    return early


def _deduplicate_tiled_detections(
    detections: Sequence[_TiledDetection],
    tiles: Sequence[tuple[int, int]],
) -> tuple[list[tuple[list[list[float]], str]], int]:
    """Deduplicate cross-tile detections while preserving all same-tile stacked labels."""
    kept: list[_TiledDetection] = []
    dropped = 0
    for det in detections:
        if _is_clipped_at_interior_seam(det, tiles):
            log.debug(
                "Dropped interior-seam clipped sliver %r from tile %d (y=%.1f..%.1f)",
                det.text,
                det.tile_idx,
                det.y0,
                det.y1,
            )
            dropped += 1
            continue
        matching_indices = [
            idx for idx, existing in enumerate(kept) if _are_cross_tile_duplicates(existing, det)
        ]
        if not matching_indices:
            kept.append(det)
            continue
        if all(_pick_preferred_detection(kept[idx], det, tiles) is det for idx in matching_indices):
            for idx in reversed(matching_indices):
                del kept[idx]
            kept.append(det)
            dropped += len(matching_indices)
        else:
            dropped += 1
    return [(det.box, det.text) for det in kept], dropped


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
    if ocr_runner is None and not _has_crop_ink(header):
        log.debug(
            "Header instrument OCR on %s (y<%.1f): skipped blank crop (%dx%d)",
            Path(png_path).name,
            top_y,
            header.shape[1],
            header.shape[0],
        )
        return None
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

    h_px, w_px = img.shape[:2]
    safe_crop_x = max(1, min(int(crop_x), w_px))
    crop_y0 = max(0, math.floor(float(y_lo)) - _Y_CROP_PAD_PX)
    crop_y1 = min(h_px, math.ceil(float(y_hi)) + _Y_CROP_PAD_PX)
    if crop_y1 <= crop_y0:
        log.debug(
            "Left-margin OCR on %s skipped: empty clamped Y band (%d..%d for y_lo=%.1f, y_hi=%.1f)",
            Path(png_path).name,
            crop_y0,
            crop_y1,
            y_lo,
            y_hi,
        )
        return fallbacks

    margin = img[crop_y0:crop_y1, :safe_crop_x]
    if ocr_runner is None and not _has_crop_ink(margin):
        log.debug(
            "Left-margin OCR on %s (x=0..%d, y=%d..%d): skipped blank margin crop",
            Path(png_path).name,
            safe_crop_x,
            crop_y0,
            crop_y1,
        )
        return fallbacks

    tiles, overlap_px = _build_margin_tiles(crop_y0, crop_y1, median_gap)
    log.info(
        "Running left-margin OCR on %s (x=0..%d px, y=%d..%d px, tiles=%d, overlap=%d px, median_gap=%.1f px)",
        Path(png_path).name,
        safe_crop_x,
        crop_y0,
        crop_y1,
        len(tiles),
        overlap_px,
        median_gap,
    )

    ocr_items: list[tuple[list[list[float]], str]] = []
    if len(tiles) == 1:
        ty0, _ty1 = tiles[0]
        boxes_raw, txts_raw = run_rapidocr_on_crop(
            margin, ocr_reader=ocr_reader, ocr_dir=ocr_dir, ocr_runner=ocr_runner
        )
        for box, text in zip(boxes_raw, txts_raw, strict=False):
            clean_t = str(text).strip()
            if not clean_t or len(box) == 0:
                continue
            restored_box = [[float(pt[0]), float(pt[1]) + ty0] for pt in box]
            ocr_items.append((restored_box, clean_t))
    else:
        tiled_detections: list[_TiledDetection] = []
        skipped_tiles = 0
        for tile_idx, (ty0, ty1) in enumerate(tiles):
            tile_crop = img[ty0:ty1, :safe_crop_x]
            if ocr_runner is None and not _has_crop_ink(tile_crop):
                skipped_tiles += 1
                log.debug(
                    "Left-margin OCR tile %d/%d on %s (y=%d..%d): skipped blank crop",
                    tile_idx + 1,
                    len(tiles),
                    Path(png_path).name,
                    ty0,
                    ty1,
                )
                continue
            boxes_raw, txts_raw = run_rapidocr_on_crop(
                tile_crop, ocr_reader=ocr_reader, ocr_dir=ocr_dir, ocr_runner=ocr_runner
            )
            log.debug(
                "Left-margin OCR tile %d/%d on %s (y=%d..%d): %d raw detections",
                tile_idx + 1,
                len(tiles),
                Path(png_path).name,
                ty0,
                ty1,
                len(boxes_raw),
            )
            for box, text in zip(boxes_raw, txts_raw, strict=False):
                clean_t = str(text).strip()
                if not clean_t or len(box) == 0:
                    continue
                restored_box = [[float(pt[0]), float(pt[1]) + ty0] for pt in box]
                xs = [pt[0] for pt in restored_box]
                ys = [pt[1] for pt in restored_box]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                tiled_detections.append(
                    _TiledDetection(
                        tile_idx=tile_idx,
                        box=restored_box,
                        text=clean_t,
                        norm_text=_normalize_dedup_text(clean_t),
                        x0=x0,
                        y0=y0,
                        x1=x1,
                        y1=y1,
                        cy=0.5 * (y0 + y1),
                        clearance=min(y0 - float(ty0), float(ty1) - y1),
                    )
                )
        ocr_items, dedup_dropped = _deduplicate_tiled_detections(tiled_detections, tiles)
        log.debug(
            "Left-margin OCR tiling on %s: %d kept, %d duplicate(s) dropped, %d blank tile(s) skipped across %d tiles",
            Path(png_path).name,
            len(ocr_items),
            dedup_dropped,
            skipped_tiles,
            len(tiles),
        )

    assigned: list[list[tuple[float, str]]] = [[] for _ in staff_cys]
    for box, clean_t in ocr_items:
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
