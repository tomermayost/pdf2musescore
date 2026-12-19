"""Shared stdlib-only MusicXML constants, key-signature math, and element-ordering helpers."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from typing import Any

log = logging.getLogger(__name__)

SECTION_BAR_STYLES: frozenset[str] = frozenset({"light-light", "heavy-heavy", "light-heavy"})
SHARP_ORDER: tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
FLAT_ORDER: tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")
_MUSIC_EVENT_TAGS: frozenset[str] = frozenset({"note", "backup", "forward"})


def wrap_fifths(fifths: int) -> int:
    """Wrap a circle-of-fifths key value into ``[-6, +5]``."""
    return ((fifths + 6) % 12) - 6


def fifths_to_key_alters(fifths: int) -> dict[str, int]:
    """Return diatonic step alterations (``-1``, ``0``, ``+1``) implied by ``fifths``."""
    alters = dict.fromkeys("CDEFGAB", 0)
    wf = wrap_fifths(fifths)
    if wf > 0:
        for step in SHARP_ORDER[: min(7, wf)]:
            alters[step] = 1
    elif wf < 0:
        for step in FLAT_ORDER[: min(7, -wf)]:
            alters[step] = -1
    return alters


def insert_child_in_order(
    parent: ET.Element,
    child: ET.Element,
    order_idx: dict[str, int],
) -> None:
    """Insert ``child`` into ``parent`` following the tag rank mapping ``order_idx``."""
    target_rank = order_idx.get(child.tag, len(order_idx))
    for idx, existing in enumerate(parent):
        if order_idx.get(existing.tag, len(order_idx)) > target_rank:
            parent.insert(idx, child)
            return
    parent.append(child)


def new_boundary_attr_state() -> dict[str, Any]:
    """Return a fresh per-part attribute tracking state for :func:`dedup_boundary_attributes`."""
    return {
        "divisions": None,
        "staves": None,
        "keys": {},
        "times": {},
        "clefs": {},
    }


def _normalize_pos_int(raw: str | None) -> str | None:
    txt = (raw or "").strip()
    if txt.isdigit() and int(txt) > 0:
        return str(int(txt))
    return None


def _normalize_signed_int(raw: str | None) -> str | None:
    txt = (raw or "").strip()
    if not txt:
        return None
    try:
        return str(int(txt))
    except ValueError:
        return txt


def _key_signature(key_el: ET.Element) -> tuple[Any, ...] | None:
    fifths_el = key_el.find("fifths")
    fifths_norm = _normalize_signed_int(fifths_el.text) if fifths_el is not None else None
    mode = (key_el.findtext("mode") or "").strip().lower()
    cancels = tuple(
        (_normalize_signed_int(c.text) or "", (c.get("location") or "").strip().lower())
        for c in key_el.findall("cancel")
    )
    non_trad = tuple(
        (ch.tag, (ch.text or "").strip())
        for ch in key_el
        if ch.tag in ("key-step", "key-alter", "key-octave")
    )
    if fifths_norm is None and not non_trad:
        return None
    return (fifths_norm, mode, cancels, non_trad)


def _time_signature(time_el: ET.Element) -> tuple[Any, ...] | None:
    children = tuple(
        (
            ch.tag,
            (ch.text or "").strip(),
            tuple((sub.tag, (sub.text or "").strip()) for sub in ch),
        )
        for ch in time_el
    )
    if not children:
        return None
    symbol = (time_el.get("symbol") or "").strip().lower()
    return (symbol, children)


def _clef_signature(clef_el: ET.Element) -> tuple[str, str, str] | None:
    sign = (clef_el.findtext("sign") or "").strip()
    if not sign:
        return None
    line = (clef_el.findtext("line") or "").strip()
    oct_raw = (clef_el.findtext("clef-octave-change") or "").strip()
    oct_norm = ""
    if oct_raw:
        parsed = _normalize_signed_int(oct_raw)
        oct_norm = "" if parsed == "0" else (parsed or oct_raw)
    return (sign, line, oct_norm)


def _scoped_matches(mapping: dict[str, Any], num: str, sig: Any) -> bool:
    if num == "":
        return bool(mapping.get("") == sig)
    if num in mapping:
        return bool(mapping[num] == sig)
    return bool(mapping.get("") == sig)


def _scoped_update(mapping: dict[str, Any], num: str, sig: Any) -> None:
    if num == "":
        mapping.clear()
        mapping[""] = sig
    else:
        mapping.pop("", None)
        mapping[num] = sig


def dedup_boundary_attributes(
    measure: ET.Element,
    is_later_page_start: bool,
    state: dict[str, Any],
    *,
    preserve_time: bool = False,
) -> int:
    """Remove redundant leading divisions/staves/key/time/clef on page boundaries while preserving changes.

    Mid-measure ``<attributes>`` appearing after any ``<note>``, ``<backup>``, or ``<forward>`` are never
    stripped (only tracked to keep ``state`` accurate for subsequent page boundaries). Cue clefs marked
    ``additional="yes"`` are left untouched and do not overwrite primary staff clef state.
    """
    keys_state: dict[str, Any] = state.setdefault("keys", {})
    times_state: dict[str, Any] = state.setdefault("times", {})
    clefs_state: dict[str, Any] = state.setdefault("clefs", {})

    removed = 0
    seen_music = False
    for child in list(measure):
        if child.tag in _MUSIC_EVENT_TAGS:
            seen_music = True
            continue
        if child.tag != "attributes":
            continue

        attrs = child
        can_strip = is_later_page_start and not seen_music
        before_removed = removed

        div_el = attrs.find("divisions")
        if div_el is not None:
            div_norm = _normalize_pos_int(div_el.text)
            if can_strip and div_norm is not None and div_norm == state.get("divisions"):
                attrs.remove(div_el)
                removed += 1
            elif div_norm is not None:
                state["divisions"] = div_norm

        staves_el = attrs.find("staves")
        if staves_el is not None:
            staves_norm = _normalize_pos_int(staves_el.text)
            if can_strip and staves_norm is not None and staves_norm == state.get("staves"):
                attrs.remove(staves_el)
                removed += 1
            elif staves_norm is not None:
                state["staves"] = staves_norm

        for key_el in list(attrs.findall("key")):
            key_sig = _key_signature(key_el)
            if key_sig is None:
                continue
            key_num = (key_el.get("number") or "").strip()
            if can_strip and _scoped_matches(keys_state, key_num, key_sig):
                attrs.remove(key_el)
                removed += 1
            else:
                _scoped_update(keys_state, key_num, key_sig)

        for time_el in list(attrs.findall("time")):
            time_sig = _time_signature(time_el)
            if time_sig is None:
                continue
            time_num = (time_el.get("number") or "").strip()
            if can_strip and not preserve_time and _scoped_matches(times_state, time_num, time_sig):
                attrs.remove(time_el)
                removed += 1
            else:
                _scoped_update(times_state, time_num, time_sig)

        for clef_el in list(attrs.findall("clef")):
            if (clef_el.get("additional") or "").strip().lower() == "yes":
                continue
            clef_sig = _clef_signature(clef_el)
            if clef_sig is None:
                continue
            clef_num = (clef_el.get("number") or "1").strip() or "1"
            if can_strip and clefs_state.get(clef_num) == clef_sig:
                attrs.remove(clef_el)
                removed += 1
            else:
                clefs_state[clef_num] = clef_sig

        if removed > before_removed and len(attrs) == 0:
            measure.remove(attrs)

    if removed:
        log.debug(
            "Stripped %d redundant boundary attribute(s) on measure %s (preserve_time=%s)",
            removed,
            measure.get("number", "?"),
            preserve_time,
        )
    return removed
