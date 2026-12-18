"""Shared RapidOCR invocation and bounding-box exclusion helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .logging_setup import refresh_rapidocr_logger_level


def run_rapidocr_on_crop(
    crop: np.ndarray,
    *,
    ocr_reader: Any = None,
    ocr_dir: Path | None = None,
    ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
) -> tuple[Sequence[Any], Sequence[str]]:
    """Run RapidOCR (or a test ``ocr_runner``) on ``crop`` and return ``(boxes, texts)``."""
    if ocr_runner is not None:
        return ocr_runner(crop)
    reader = ocr_reader
    if reader is None:  # pragma: no cover - live RapidOCR init
        from .model_store import create_rapidocr_reader

        reader = create_rapidocr_reader(ocr_dir)
    refresh_rapidocr_logger_level()
    res = reader(crop)
    txts_raw = list(res.txts) if getattr(res, "txts", None) is not None else []
    boxes_raw = list(res.boxes) if getattr(res, "boxes", None) is not None else []
    return boxes_raw, txts_raw


def overlaps_excluded_box(
    box: Sequence[Any],
    y0: int,
    exclude_boxes: Sequence[tuple[float, float, float, float]],
) -> bool:
    """Return True when band-local ``box`` (offset by ``y0``) overlaps any full-page box in ``exclude_boxes``."""
    if not exclude_boxes:
        return False
    xs = [float(pt[0]) for pt in box]
    ys = [float(pt[1]) + y0 for pt in box]
    bx0, bx1 = min(xs), max(xs)
    by0, by1 = min(ys), max(ys)
    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)
    b_area = max(1.0, (bx1 - bx0) * (by1 - by0))
    for ex0, ey0, ex1, ey1 in exclude_boxes:
        if (ex0 - 4.0) <= cx <= (ex1 + 4.0) and (ey0 - 4.0) <= cy <= (ey1 + 4.0):
            return True
        inter_w = max(0.0, min(bx1, ex1) - max(bx0, ex0))
        inter_h = max(0.0, min(by1, ey1) - max(by0, ey0))
        if (inter_w * inter_h) >= 0.50 * b_area:
            return True
    return False
