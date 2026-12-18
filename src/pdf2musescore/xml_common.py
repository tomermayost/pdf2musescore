"""Shared stdlib-only MusicXML constants, key-signature math, and element-ordering helpers."""

from __future__ import annotations

import xml.etree.ElementTree as ET

SECTION_BAR_STYLES: frozenset[str] = frozenset({"light-light", "heavy-heavy", "light-heavy"})
SHARP_ORDER: tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
FLAT_ORDER: tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")


def wrap_fifths(fifths: int) -> int:
    """Wrap a circle-of-fifths key value into ``[-6, +5]``."""
    return ((fifths + 6) % 12) - 6


def fifths_to_key_alters(fifths: int) -> dict[str, int]:
    """Return diatonic step alterations (``-1``, ``0``, ``+1``) implied by ``fifths``."""
    alters = {step: 0 for step in "CDEFGAB"}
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
