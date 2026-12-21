"""MusicXML work/movement title validation, header credit emission, and title helper utilities."""

from __future__ import annotations

import logging
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable

from ..sections import (
    fold_accents,
    insert_score_header_child,
    is_garbled_page_title,
    matches_running_part_name,
    validate_section_title_with_reason,
)
from ..xml_common import insert_child_in_order
from .xml_utils import (
    _DEFAULT_PAGE_HEIGHT_TENTHS,
    _DEFAULT_PAGE_MARGIN_TENTHS,
    _DEFAULT_PAGE_WIDTH_TENTHS,
    _DEFAULTS_CHILD_ORDER_IDX,
)

log = logging.getLogger(__name__)

_CREDIT_SUBTITLE_Y_OFFSET_TENTHS = 57.15
_CREDIT_TITLE_FONT_SIZE = "22"
_CREDIT_SUBTITLE_FONT_SIZE = "14"


def _has_explicit_title(root: ET.Element) -> bool:
    for xp in ("movement-title", "work/work-title"):
        el = root.find(xp)
        if el is not None and (el.text or "").strip():
            return True
    return False


def _first_system_rehearsals(part: ET.Element | None) -> set[str]:
    if part is None:
        return set()
    labels: set[str] = set()
    for mi, measure in enumerate(part.findall("measure")):
        if mi > 0:
            pr = measure.find("print")
            if pr is not None and pr.get("new-system") == "yes":
                break
        for reh in measure.findall("./direction/direction-type/rehearsal"):
            txt = (reh.text or "").strip()
            if txt:
                labels.add(txt)
    return labels


def ends_with_final_barline(part: ET.Element | None) -> bool:
    """Return True if the last measure of ``part`` contains a final barline style."""
    if part is None:
        return False
    measures = part.findall("measure")
    if not measures:
        return False
    for bl in measures[-1].findall("barline"):
        style = (bl.findtext("bar-style") or "").strip().lower()
        if style in ("light-heavy", "heavy-heavy"):
            return True
    return False


_ends_with_final_barline = ends_with_final_barline


_GENERIC_PAGE_TITLE_RE = re.compile(r"^page\s+\d+$", re.IGNORECASE)


def _normalize_title_key(text: str) -> str:
    return re.sub(r"\s+", " ", fold_accents(text).strip()).rstrip(".:,").strip().casefold()


def _validate_work_title_candidate(
    text: str,
    *,
    part_names_lower: Iterable[str] = (),
) -> tuple[bool, str]:
    """Validate whether a detected title candidate is clean enough to preserve as `<work-title>`."""
    raw = (text or "").strip()
    if not raw:
        return False, "empty"
    if is_garbled_page_title(raw):
        return False, "garbled"
    cleaned = re.sub(r"\s+", " ", raw).strip()
    if _GENERIC_PAGE_TITLE_RE.match(cleaned):
        return False, "generic"
    if matches_running_part_name(cleaned, part_names_lower):
        return False, "running-part"
    is_valid, reason = validate_section_title_with_reason(cleaned, part_names_lower=part_names_lower)
    if not is_valid:
        return False, reason
    return True, "valid"


def _set_work_title(root: ET.Element, text: str) -> None:
    """Set `<work><work-title>` in MusicXML 4.0 schema order (`work-number`, `work-title`, `opus`)."""
    work = root.find("work")
    if work is None:
        work = ET.Element("work")
        insert_score_header_child(root, work)
    wt = work.find("work-title")
    if wt is None:
        wt = ET.Element("work-title")
        insert_idx = 0
        for i, child in enumerate(list(work)):
            if child.tag == "work-number":
                insert_idx = i + 1
            else:
                break
        work.insert(insert_idx, wt)
    wt.text = text


def _strip_title_subtitle_credits(root: ET.Element) -> int:
    """Remove direct ``<credit>`` children whose ``<credit-type>`` is ``title`` or ``subtitle``."""
    removed = 0
    for credit in list(root.findall("credit")):
        ctypes = {
            (ct.text or "").strip().lower()
            for ct in credit.findall("credit-type")
            if (ct.text or "").strip()
        }
        if ctypes & {"title", "subtitle"}:
            root.remove(credit)
            removed += 1
    if removed:
        log.debug("Stripped %d title/subtitle <credit> element(s)", removed)
    return removed


def _parse_layout_float(raw: str | None, *, default: float, positive: bool) -> float:
    if raw is None:
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    if positive and val <= 0.0:
        return default
    if not positive and val < 0.0:
        return default
    return val


def finalize_header_credits(root: ET.Element) -> bool:
    """Emit centered Page-1 ``title``/``subtitle`` ``<credit>`` elements when both distinct titles exist.

    Acts only when ``root`` contains both a non-empty ``<work><work-title>`` and a distinct non-empty
    ``<movement-title>`` (compared via :func:`_normalize_title_key`); otherwise returns ``False`` without
    mutating ``root``. Existing ``title``/``subtitle`` ``<credit>`` elements are stripped first for
    idempotency while preserving other credits (e.g. ``composer``, ``lyricist``, ``rights``).

    When ``<defaults>`` lacks a ``<page-layout>``, this inserts ``<scaling>`` (``7 mm / 40 tenths``) if
    absent and a ``<page-layout>`` of ``1233.71 x 1596.57`` tenths with ``85.7143``-tenths (``15 mm``)
    margins. Those dimensions match MuseScore 4's built-in MusicXML default (US Letter) when
    ``<page-layout>`` is absent, preventing MuseScore 4's 1-gigapixel-page bug (which occurs if
    ``<page-layout>`` lacks ``<scaling>``) and ensuring centered ``<style>title</style>`` +
    ``<style>subtitle</style>`` placement inside the Page-1 ``VBox`` without altering page geometry.
    """
    work_title = (root.findtext("./work/work-title") or "").strip()
    movement_title = (root.findtext("movement-title") or "").strip()
    if (
        not work_title
        or not movement_title
        or _normalize_title_key(work_title) == _normalize_title_key(movement_title)
    ):
        return False

    _strip_title_subtitle_credits(root)

    defaults = root.find("defaults")
    if defaults is None:
        defaults = ET.Element("defaults")
        insert_score_header_child(root, defaults)

    if defaults.find("scaling") is None:
        scaling = ET.Element("scaling")
        ET.SubElement(scaling, "millimeters").text = "7"
        ET.SubElement(scaling, "tenths").text = "40"
        insert_child_in_order(defaults, scaling, _DEFAULTS_CHILD_ORDER_IDX)

    pl = defaults.find("page-layout")
    if pl is None:
        pl = ET.Element("page-layout")
        ET.SubElement(pl, "page-height").text = f"{_DEFAULT_PAGE_HEIGHT_TENTHS:.2f}"
        ET.SubElement(pl, "page-width").text = f"{_DEFAULT_PAGE_WIDTH_TENTHS:.2f}"
        pm_new = ET.SubElement(pl, "page-margins", type="both")
        margin_txt = f"{_DEFAULT_PAGE_MARGIN_TENTHS:.4f}"
        for tag in ("left-margin", "right-margin", "top-margin", "bottom-margin"):
            ET.SubElement(pm_new, tag).text = margin_txt
        insert_child_in_order(defaults, pl, _DEFAULTS_CHILD_ORDER_IDX)

    page_w = _parse_layout_float(pl.findtext("page-width"), default=_DEFAULT_PAGE_WIDTH_TENTHS, positive=True)
    page_h = _parse_layout_float(pl.findtext("page-height"), default=_DEFAULT_PAGE_HEIGHT_TENTHS, positive=True)
    pm = pl.find("./page-margins[@type='both']")
    if pm is None:
        pm = pl.find("./page-margins[@type='odd']")
    if pm is None:
        pm = pl.find("page-margins")
    top_margin = _parse_layout_float(
        pm.findtext("top-margin") if pm is not None else None,
        default=_DEFAULT_PAGE_MARGIN_TENTHS,
        positive=False,
    )

    center_x = page_w / 2.0
    title_y = page_h - top_margin
    subtitle_y = max(0.0, title_y - _CREDIT_SUBTITLE_Y_OFFSET_TENTHS)

    for ctype, text, y_pos, font_size in (
        ("title", work_title, title_y, _CREDIT_TITLE_FONT_SIZE),
        ("subtitle", movement_title, subtitle_y, _CREDIT_SUBTITLE_FONT_SIZE),
    ):
        credit = ET.Element("credit", page="1")
        ET.SubElement(credit, "credit-type").text = ctype
        words = ET.SubElement(
            credit,
            "credit-words",
            {
                "default-x": f"{center_x:.2f}",
                "default-y": f"{y_pos:.2f}",
                "justify": "center",
                "valign": "top",
                "font-size": font_size,
            },
        )
        words.text = text
        insert_score_header_child(root, credit)

    log.debug(
        "Emitted centered Page-1 header credits (title=%r, subtitle=%r, page=%.2fx%.2f, top_margin=%.2f)",
        work_title,
        movement_title,
        page_w,
        page_h,
        top_margin,
    )
    return True


def apply_work_title(
    root: ET.Element,
    *,
    title: str | None = None,
    fallback_title: str | None = None,
    part_names_lower: Iterable[str] = (),
) -> str | None:
    """Resolve and apply `<work><work-title>` on ``root`` (Page 1 only in multi-page merges).

    Precedence:
    1. Explicit ``title`` override (non-empty after strip): removes any detected ``<movement-title>``,
       strips stale ``title``/``subtitle`` ``<credit>`` elements (consistent with #44), and sets
       ``<work-title>``.
    2. Neither ``title`` nor ``fallback_title`` supplied: leaves existing title metadata and credits
       untouched and returns ``None``.
    3. ``fallback_title`` supplied without explicit ``title``: strips stale ``title``/``subtitle``
       ``<credit>`` elements, preserves a valid detected ``<work-title>`` (keeping a distinct valid
       ``<movement-title>`` subtitle, removing empty/duplicate/invalid ``<movement-title>``), else
       promotes a valid ``<movement-title>`` into ``<work-title>``, else falls back to ``fallback_title``.

    Note: This helper manages metadata only and never touches ``<defaults>`` or writes ``<credit>``
    coordinates (call :func:`finalize_header_credits` after page layout is finalized). In multi-page
    merges only Page 1 (``roots[0]``) is inspected; Page 2+ roots are not mutated. A clean standalone
    composer/credit line emitted as the sole top OCR box (e.g. ``"J. S. Bach"``) passes section-title
    validation and is preserved as an accepted residual OCR risk.
    """
    explicit = (title or "").strip()
    fallback = (fallback_title or "").strip()

    if explicit:
        mt_el = root.find("movement-title")
        if mt_el is not None:
            root.remove(mt_el)
        _strip_title_subtitle_credits(root)
        _set_work_title(root, explicit)
        log.info("Applied explicit <work-title> override: %r", explicit)
        return explicit

    if not fallback:
        return None

    _strip_title_subtitle_credits(root)

    wt_el = root.find("./work/work-title")
    wt_raw = (wt_el.text or "").strip() if wt_el is not None else ""
    wt_valid, wt_reason = _validate_work_title_candidate(wt_raw, part_names_lower=part_names_lower)

    if wt_valid and wt_el is not None:
        wt_clean = re.sub(r"\s+", " ", wt_raw).strip()
        wt_el.text = wt_clean
        mt_el = root.find("movement-title")
        if mt_el is not None:
            mt_raw = (mt_el.text or "").strip()
            mt_valid, mt_reason = _validate_work_title_candidate(mt_raw, part_names_lower=part_names_lower)
            if not mt_valid or _normalize_title_key(mt_raw) == _normalize_title_key(wt_clean):
                root.remove(mt_el)
                log.debug(
                    "Removed redundant/invalid <movement-title> %r alongside preserved <work-title> %r (reason=%s)",
                    mt_raw,
                    wt_clean,
                    "duplicate" if mt_valid else mt_reason,
                )
            else:
                mt_el.text = re.sub(r"\s+", " ", mt_raw).strip()
                log.debug(
                    "Preserved distinct valid <movement-title> %r alongside <work-title> %r",
                    mt_el.text,
                    wt_clean,
                )
        log.info("Preserved detected <work-title> %r (fallback unused)", wt_clean)
        return wt_clean

    if wt_raw:
        log.debug("Rejected detected <work-title> %r (reason=%s)", wt_raw, wt_reason)

    mt_el = root.find("movement-title")
    mt_raw = (mt_el.text or "").strip() if mt_el is not None else ""
    mt_valid, mt_reason = _validate_work_title_candidate(mt_raw, part_names_lower=part_names_lower)

    if mt_valid and mt_el is not None:
        mt_clean = re.sub(r"\s+", " ", mt_raw).strip()
        root.remove(mt_el)
        _set_work_title(root, mt_clean)
        log.info("Promoted detected <movement-title> %r to <work-title> (fallback unused)", mt_clean)
        return mt_clean

    if mt_raw:
        log.debug("Rejected detected <movement-title> %r (reason=%s)", mt_raw, mt_reason)

    if mt_el is not None:
        root.remove(mt_el)
    _set_work_title(root, fallback)
    log.info(
        "Applied fallback <work-title> %r (detected title rejected: work=%s, movement=%s)",
        fallback,
        wt_reason,
        mt_reason,
    )
    return fallback
