"""Shared RapidOCR invocation and bounding-box exclusion helpers."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .logging_setup import refresh_rapidocr_logger_level

log = logging.getLogger(__name__)


def _is_rapidocr_error(exc: Exception) -> bool:
    """Return True when ``exc`` is a ``rapidocr.main.RapidOCRError``."""
    try:
        from rapidocr.main import RapidOCRError

        return isinstance(exc, RapidOCRError)
    except ImportError:  # pragma: no cover - optional when rapidocr absent
        return type(exc).__name__ == "RapidOCRError"


def _filter_by_rec_score(
    boxes_raw: list[Any],
    txts_raw: list[str],
    scores_raw: Sequence[Any] | None,
    min_score: float | None,
) -> tuple[list[Any], list[str]]:
    """Filter ``(boxes_raw, txts_raw)`` by ``min_score`` when scores are available."""
    if min_score is None or scores_raw is None or not txts_raw:
        return boxes_raw, txts_raw
    has_matching_boxes = len(boxes_raw) == len(txts_raw)
    kept_boxes: list[Any] = []
    kept_txts: list[str] = []
    for idx, (txt, sc) in enumerate(zip(txts_raw, scores_raw, strict=False)):
        if float(sc) >= min_score:
            kept_txts.append(txt)
            if has_matching_boxes:
                kept_boxes.append(boxes_raw[idx])
        else:
            log.debug("Dropped low-confidence OCR %r (score=%.3f < %.3f)", txt, float(sc), min_score)
    return (kept_boxes if has_matching_boxes else boxes_raw), kept_txts


def run_rapidocr_on_crop(
    crop: np.ndarray,
    *,
    ocr_reader: Any = None,
    ocr_dir: Path | None = None,
    ocr_runner: Callable[[np.ndarray], tuple[Sequence[Any], Sequence[str]]] | None = None,
    use_det: bool = True,
    use_cls: bool = True,
    min_rec_score: float | None = None,
) -> tuple[Sequence[Any], Sequence[str]]:
    """Run RapidOCR (or a test ``ocr_runner``) on ``crop`` and return ``(boxes, texts)``.

    Only full pipeline ``(use_det=True, use_cls=True)`` and stateless recognition-only
    ``(use_det=False, use_cls=False)`` modes are supported so shared ``RapidOCR`` instances
    never have their ``use_det`` / ``use_cls`` flags mutated across threads or pages.
    When ``min_rec_score`` is given and the reader exposes ``res.scores``, entries scoring
    below ``min_rec_score`` are filtered out.
    """
    if bool(use_det) != bool(use_cls):
        raise ValueError(
            "run_rapidocr_on_crop only supports (use_det=True, use_cls=True) or "
            "(use_det=False, use_cls=False) to avoid mutating RapidOCR instance state"
        )
    if ocr_runner is not None:
        return ocr_runner(crop)
    reader = ocr_reader
    if reader is None:  # pragma: no cover - live RapidOCR init
        from .model_store import create_rapidocr_reader

        reader = create_rapidocr_reader(ocr_dir)
    refresh_rapidocr_logger_level()
    if use_det and use_cls:
        res = reader(crop)
        txts_raw = list(res.txts) if getattr(res, "txts", None) is not None else []
        boxes_raw = list(res.boxes) if getattr(res, "boxes", None) is not None else []
        return _filter_by_rec_score(boxes_raw, txts_raw, getattr(res, "scores", None), min_rec_score)

    if callable(getattr(reader, "recognize_txt", None)):
        # RapidOCR.__call__(use_det=False, use_cls=False) mutates self.use_det / self.use_cls
        # persistently on the shared reader instance (breaking subsequent calls such as
        # homr/title_detection.py expecting .boxes). Calling recognize_txt() directly is
        # stateless and thread-safe; unlike RapidOCR.build_final_output(), it does not
        # apply text_score filtering, so filter scores explicitly below.
        load_img = getattr(reader, "load_img", None)
        if callable(load_img):
            rec_crop = load_img(crop)
        else:
            rec_crop = crop
            if rec_crop.ndim == 2:
                rec_crop = np.stack((rec_crop, rec_crop, rec_crop), axis=-1)
            elif rec_crop.ndim == 3 and rec_crop.shape[2] == 4:
                rec_crop = rec_crop[:, :, :3]
        try:
            res = reader.recognize_txt([rec_crop])
        except Exception as exc:
            if _is_rapidocr_error(exc):
                log.debug("RapidOCR recognize_txt returned empty result: %s", exc)
                return [], []
            raise
        raw_txts = list(res.txts) if getattr(res, "txts", None) is not None else []
        thresh = (
            float(min_rec_score)
            if min_rec_score is not None
            else float(getattr(getattr(getattr(reader, "cfg", None), "Global", None), "text_score", 0.5))
        )
        return _filter_by_rec_score([], raw_txts, getattr(res, "scores", None), thresh)

    # Lightweight callable test doubles without recognize_txt().
    try:
        res = reader(crop, use_det=False, use_cls=False, use_rec=True)
    except TypeError as exc:
        msg = str(exc)
        if "unexpected keyword argument" not in msg or not any(
            kw in msg for kw in ("use_det", "use_cls", "use_rec")
        ):
            raise
        log.debug(
            "OCR reader %r does not accept use_det/use_cls/use_rec kwargs; falling back to default call",
            type(reader).__name__,
        )
        res = reader(crop)
    txts_raw = list(res.txts) if getattr(res, "txts", None) is not None else []
    boxes_raw = list(res.boxes) if getattr(res, "boxes", None) is not None else []
    return _filter_by_rec_score(boxes_raw, txts_raw, getattr(res, "scores", None), min_rec_score)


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
