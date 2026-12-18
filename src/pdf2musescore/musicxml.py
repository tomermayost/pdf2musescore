"""Read MusicXML (.mxl / .musicxml), sanitize tuplets/tremolos, merge pages, and apply score post-processing."""

from __future__ import annotations

import copy
import logging
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, NamedTuple, Optional, Sequence

from musicxml_instruments import (
    Transposition,
    apply_to_score_part,
    is_unpitched_percussion_label,
    resolve_instrument,
    sync_part_transpose as _lib_sync_part_transpose,
)

from .options import ConversionOptions
from .sections import (
    fold_accents,
    has_section_heading,
    insert_score_header_child,
    is_garbled_page_title,
    matches_running_part_name,
    validate_section_title_with_reason,
)

if TYPE_CHECKING:  # pragma: no cover
    from .fullscore.instruments import InstrumentPlaybackProfile

log = logging.getLogger(__name__)


class MergeError(ValueError):
    pass


_STEP_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SEMITONE_TO_STEP_ALTER: dict[int, tuple[str, int]] = {
    0: ("C", 0),
    1: ("C", 1),
    2: ("D", 0),
    3: ("E", -1),
    4: ("E", 0),
    5: ("F", 0),
    6: ("F", 1),
    7: ("G", 0),
    8: ("A", -1),
    9: ("A", 0),
    10: ("B", -1),
    11: ("B", 0),
}
_CLEF_MAP: dict[str, tuple[str, str]] = {
    "treble": ("G", "2"),
    "bass": ("F", "4"),
    "alto": ("C", "3"),
    "tenor": ("C", "4"),
}
_SEMITONE_FIFTHS_SHIFT = (0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5)
_SHARP_ORDER: tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER: tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")
_ALTER_TO_ACCIDENTAL: dict[int, str] = {
    -2: "flat-flat",
    -1: "flat",
    0: "natural",
    1: "sharp",
    2: "double-sharp",
}
_NOTE_TAGS_AFTER_TIME_MOD = frozenset({"stem", "notehead", "notehead-text", "staff", "beam", "notations", "lyric", "play"})
_NOTE_AFTER_ACCIDENTAL = frozenset(
    {"time-modification", "stem", "notehead", "notehead-text", "staff", "beam", "notations", "lyric", "play"}
)
_ATTR_CHILD_ORDER: tuple[str, ...] = (
    "footnote",
    "level",
    "divisions",
    "key",
    "time",
    "staves",
    "part-symbol",
    "instruments",
    "clef",
    "staff-details",
    "transpose",
    "directive",
    "measure-style",
)
_ATTR_CHILD_ORDER_IDX: dict[str, int] = {tag: i for i, tag in enumerate(_ATTR_CHILD_ORDER)}
_BARLINE_CHILD_ORDER: tuple[str, ...] = (
    "bar-style",
    "footnote",
    "level",
    "wavy-line",
    "segno",
    "coda",
    "fermata",
    "ending",
    "repeat",
)
_BARLINE_CHILD_ORDER_IDX: dict[str, int] = {tag: i for i, tag in enumerate(_BARLINE_CHILD_ORDER)}
_DEFAULTS_CHILD_ORDER: tuple[str, ...] = (
    "scaling",
    "concert-score",
    "page-layout",
    "system-layout",
    "staff-layout",
    "appearance",
    "music-font",
    "word-font",
    "lyric-font",
    "lyric-language",
)
_DEFAULTS_CHILD_ORDER_IDX: dict[str, int] = {tag: i for i, tag in enumerate(_DEFAULTS_CHILD_ORDER)}
_DEFAULT_PAGE_WIDTH_TENTHS = 1233.71
_DEFAULT_PAGE_HEIGHT_TENTHS = 1596.57
_DEFAULT_PAGE_MARGIN_TENTHS = 85.7143
_CREDIT_SUBTITLE_Y_OFFSET_TENTHS = 57.15
_CREDIT_TITLE_FONT_SIZE = "22"
_CREDIT_SUBTITLE_FONT_SIZE = "14"
_SECTION_BAR_STYLES = frozenset({"light-light", "heavy-heavy", "light-heavy"})


def _insert_child_in_order(
    parent: ET.Element,
    child: ET.Element,
    order_idx: dict[str, int],
) -> None:
    target_rank = order_idx.get(child.tag, len(order_idx))
    for idx, existing in enumerate(parent):
        if order_idx.get(existing.tag, len(order_idx)) > target_rank:
            parent.insert(idx, child)
            return
    parent.append(child)


def _insert_attr_child_in_order(attrs: ET.Element, child: ET.Element) -> None:
    """Insert ``child`` into ``<attributes>`` following MusicXML 4.0 XSD element ordering."""
    _insert_child_in_order(attrs, child, _ATTR_CHILD_ORDER_IDX)


def _insert_barline_child_in_order(barline: ET.Element, child: ET.Element) -> None:
    """Insert ``child`` into ``<barline>`` following MusicXML 4.0 XSD element ordering."""
    _insert_child_in_order(barline, child, _BARLINE_CHILD_ORDER_IDX)
TYPE_TO_QUARTERS: dict[str, Fraction] = {
    "breve": Fraction(8),
    "whole": Fraction(4),
    "half": Fraction(2),
    "quarter": Fraction(1),
    "eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
}
_STANDARD_DYNAMIC_TAGS = frozenset(
    {
        "p", "pp", "ppp", "pppp", "ppppp", "pppppp",
        "f", "ff", "fff", "ffff", "fffff", "ffffff",
        "mp", "mf",
        "sf", "sfp", "sfpp", "fp", "rf", "rfz", "sfz", "sffz", "fz", "n", "pf", "sfzp",
    }
)


def _prune_colliding_dynamics_children(dyn: ET.Element) -> int:
    """Keep at most one dynamic symbol inside ``<dynamics>``, preferring standard tags over ``<other-dynamics>``."""
    children = list(dyn)
    if len(children) <= 1:
        if len(children) == 1 and children[0].tag == "other-dynamics" and not (children[0].text or "").strip():
            dyn.remove(children[0])
            return 1
        return 0
    std_children = [ch for ch in children if ch.tag in _STANDARD_DYNAMIC_TAGS]
    if std_children:
        keep = std_children[0]
    else:
        non_empty = [ch for ch in children if ch.tag != "other-dynamics" or (ch.text or "").strip()]
        keep = non_empty[0] if non_empty else children[0]
    removed = 0
    for ch in children:
        if ch is not keep:
            dyn.remove(ch)
            removed += 1
    if keep.tag == "other-dynamics" and not (keep.text or "").strip():
        dyn.remove(keep)
        removed += 1
    return removed


def _is_pure_dynamics_direction(direction: ET.Element) -> tuple[bool, bool]:
    """Return ``(is_pure_dynamics, has_standard_tag)`` for a ``<direction>`` element."""
    dts = direction.findall("direction-type")
    if not dts:
        return False, False
    has_dyn = False
    has_std = False
    for dt in dts:
        if len(dt) == 0:
            continue
        for ch in dt:
            if ch.tag != "dynamics":
                return False, False
            has_dyn = True
            if any(d_ch.tag in _STANDARD_DYNAMIC_TAGS for d_ch in ch):
                has_std = True
    return has_dyn, has_std


def sanitize_dynamics(root: ET.Element) -> ET.Element:
    """Remove colliding children inside ``<dynamics>`` and same-beat duplicate dynamic directions."""
    removed_children = 0
    removed_dirs = 0

    for measure in root.findall(".//measure"):
        for direction in list(measure.findall("direction")):
            for dt in list(direction.findall("direction-type")):
                for dyn in list(dt.findall("dynamics")):
                    removed_children += _prune_colliding_dynamics_children(dyn)
                    if len(dyn) == 0:
                        dt.remove(dyn)
                if len(dt) == 0:
                    direction.remove(dt)
            if direction.find("direction-type") is None and direction.find("sound") is None:
                measure.remove(direction)
                removed_dirs += 1

        # Drop consecutive same-beat pure-dynamics directions on the same staff
        beat_dyn_by_staff: dict[str, tuple[ET.Element, bool]] = {}
        for child in list(measure):
            if child.tag in ("note", "forward", "backup"):
                if child.tag == "note" and child.find("grace") is not None:
                    continue
                beat_dyn_by_staff.clear()
            elif child.tag == "direction":
                is_pure, has_std = _is_pure_dynamics_direction(child)
                if not is_pure:
                    continue
                staff_id = (child.findtext("staff") or "1").strip() or "1"
                prev = beat_dyn_by_staff.get(staff_id)
                if prev is None:
                    beat_dyn_by_staff[staff_id] = (child, has_std)
                else:
                    prev_el, prev_std = prev
                    if has_std and not prev_std:
                        measure.remove(prev_el)
                        beat_dyn_by_staff[staff_id] = (child, has_std)
                    else:
                        measure.remove(child)
                    removed_dirs += 1

    if removed_children or removed_dirs:
        log.info(
            "Sanitized colliding dynamics: removed %d extra symbol(s) and %d duplicate/empty direction(s)",
            removed_children,
            removed_dirs,
        )
    return root


def sanitize_slurs(root: ET.Element) -> ET.Element:
    """Pair slurs cleanly per (staff, voice) and remove orphan stops or unclosed starts for MuseScore 4."""
    for part in root.findall("part"):
        open_slur: dict[tuple[str, str], tuple[ET.Element, ET.Element]] = {}
        for measure in part.findall("measure"):
            for note in measure.findall("note"):
                key = (note.findtext("staff", "1"), note.findtext("voice", "1"))
                for nt in note.findall("notations"):
                    sls = list(nt.findall("slur"))
                    sls.sort(key=lambda s: 0 if s.get("type") == "stop" else 1)
                    if len(sls) > 1:
                        for idx, sl in zip(
                            [i for i, ch in enumerate(nt) if ch.tag == "slur"], sls
                        ):
                            nt[idx] = sl
                    for sl in sls:
                        sl_type = sl.get("type")
                        if sl_type == "stop":
                            if key in open_slur:
                                open_slur.pop(key)
                                sl.set("number", "1")
                            else:
                                nt.remove(sl)
                        elif sl_type == "start":
                            if key in open_slur:
                                prev_nt, prev_sl = open_slur.pop(key)
                                prev_nt.remove(prev_sl)
                            sl.set("number", "1")
                            open_slur[key] = (nt, sl)
        for prev_nt, prev_sl in open_slur.values():
            prev_nt.remove(prev_sl)
    return root


def _pitch_key(note: ET.Element) -> tuple[str, str, str]:
    """Return a hashable ``(step, alter, octave)`` key for a ``<note>`` element."""
    return (
        (note.findtext("pitch/step") or "").strip(),
        (note.findtext("pitch/alter") or "").strip(),
        (note.findtext("pitch/octave") or "").strip(),
    )


def _strip_tie(note: ET.Element, tie_type: str) -> None:
    """Remove ``<tie type=tie_type/>`` and ``<notations>/<tied type=tie_type/>`` from ``note``."""
    for tie_el in list(note.findall("tie")):
        if tie_el.get("type") == tie_type:
            note.remove(tie_el)
    for nt in list(note.findall("notations")):
        had_children = len(nt) > 0
        for tied_el in list(nt.findall("tied")):
            if tied_el.get("type") == tie_type:
                nt.remove(tied_el)
        if had_children and len(nt) == 0:
            note.remove(nt)


def _insert_whole_measure_rest(
    measure: ET.Element,
    expected_dur: int,
    *,
    staff_id: str = "1",
    voice_id: Optional[str] = None,
) -> ET.Element:
    """Insert a whole-measure rest on ``staff_id`` before trailing right barlines, keeping cursor consistent."""
    staff_norm = (staff_id or "1").strip() or "1"
    dur_val = max(1, int(expected_dur))

    insert_idx = len(measure)
    while insert_idx > 0:
        ch = measure[insert_idx - 1]
        if ch.tag == "barline" and (ch.get("location") or "right").strip().lower() != "left":
            insert_idx -= 1
        else:
            break

    cursor = 0
    for el in list(measure)[:insert_idx]:
        if el.tag == "backup":
            cursor -= _note_duration(el)
        elif el.tag == "forward":
            cursor += _note_duration(el)
        elif el.tag == "note" and el.find("grace") is None and el.find("chord") is None:
            cursor += _note_duration(el)

    if cursor > 0:
        backup_el = ET.Element("backup")
        ET.SubElement(backup_el, "duration").text = str(cursor)
        measure.insert(insert_idx, backup_el)
        insert_idx += 1
    elif cursor < 0:
        forward_el = ET.Element("forward")
        ET.SubElement(forward_el, "duration").text = str(-cursor)
        measure.insert(insert_idx, forward_el)
        insert_idx += 1

    if voice_id is None:
        staff_num = int(staff_norm) if staff_norm.isdigit() and int(staff_norm) >= 1 else 1
        used_other_voices = {
            (n.findtext("voice") or "1").strip() or "1"
            for n in measure.findall("note")
            if ((n.findtext("staff") or "1").strip() or "1") != staff_norm
        }
        for fwd in measure.findall("forward"):
            f_voice = (fwd.findtext("voice") or "").strip()
            if f_voice and ((fwd.findtext("staff") or "1").strip() or "1") != staff_norm:
                used_other_voices.add(f_voice)
        cand = (staff_num - 1) * 4 + 1
        while str(cand) in used_other_voices:
            cand += 1
        chosen_voice = str(cand)
    else:
        chosen_voice = (voice_id or "1").strip() or "1"

    rest_note = ET.Element("note")
    ET.SubElement(rest_note, "rest", {"measure": "yes"})
    ET.SubElement(rest_note, "duration").text = str(dur_val)
    ET.SubElement(rest_note, "voice").text = chosen_voice
    ET.SubElement(rest_note, "staff").text = staff_norm
    measure.insert(insert_idx, rest_note)
    return rest_note


def _make_whole_rest_measure(
    number: str,
    expected_dur: int,
    *,
    staves: int = 1,
    divisions: Optional[int] = None,
    time_sig: Optional[tuple[str, str]] = None,
) -> ET.Element:
    """Create a whole-measure rest ``<measure>`` covering all ``1..max(1, staves)`` staves."""
    m = ET.Element("measure", {"number": str(number)})
    if divisions is not None or time_sig is not None:
        attrs = ET.SubElement(m, "attributes")
        if divisions is not None:
            d_el = ET.Element("divisions")
            d_el.text = str(max(1, int(divisions)))
            _insert_attr_child_in_order(attrs, d_el)
        if time_sig is not None:
            t_el = ET.Element("time")
            ET.SubElement(t_el, "beats").text = str(time_sig[0])
            ET.SubElement(t_el, "beat-type").text = str(time_sig[1])
            _insert_attr_child_in_order(attrs, t_el)
    for s in range(1, max(1, int(staves)) + 1):
        _insert_whole_measure_rest(m, expected_dur, staff_id=str(s))
    return m


def sanitize_orphan_grace_notes(root: ET.Element) -> ET.Element:
    """Remove unanchored ``<grace/>`` notes in voices/measures with no pitched principal note.

    When a ``(staff, voice)`` group within a measure contains only ``<grace/>`` notes
    (and no pitched principal notes), MuseScore 4 rejects or corrupts the measure
    (e.g. ``[2009] Incomplete measure``). This pass removes such unanchored grace notes,
    repairs any ties attached to them, and inserts a whole-measure rest if the affected
    staff becomes completely empty in that measure.
    """
    parts = root.findall("part") or [root]
    removed_graces = 0
    inserted_rests = 0
    affected_measures: set[int] = set()

    for part in parts:
        divisions: int = 1
        beats: int = 4
        beat_type: int = 4
        measures = part.findall("measure")
        if not measures and part is root:
            measures = root.findall(".//measure")

        dangling_tie_starts: dict[tuple[str, str], set[tuple[str, str, str]]] = {}
        last_pitched_event_by_sv: dict[tuple[str, str], list[ET.Element]] = {}

        for measure in measures:
            for attr in measure.findall("attributes"):
                d_txt = (attr.findtext("divisions") or "").strip()
                if d_txt.isdigit() and int(d_txt) > 0:
                    divisions = int(d_txt)
                for time_el in attr.findall("time"):
                    b_txt = (time_el.findtext("beats") or "").strip()
                    bt_txt = (time_el.findtext("beat-type") or "").strip()
                    if b_txt.isdigit() and int(b_txt) > 0:
                        beats = int(b_txt)
                    if bt_txt.isdigit() and int(bt_txt) > 0:
                        beat_type = int(bt_txt)

            sv_groups: dict[tuple[str, str], list[ET.Element]] = {}
            for note in measure.findall("note"):
                staff = (note.findtext("staff") or "1").strip() or "1"
                voice = (note.findtext("voice") or "1").strip() or "1"
                sv_groups.setdefault((staff, voice), []).append(note)

            affected_staves: set[str] = set()

            for sv_key, sv_notes in sv_groups.items():
                staff, _voice = sv_key
                graces = [n for n in sv_notes if n.find("grace") is not None]
                pitched_principals = [
                    n for n in sv_notes if n.find("grace") is None and n.find("rest") is None
                ]

                if pitched_principals:
                    pitched_events: list[list[ET.Element]] = []
                    for n in pitched_principals:
                        if n.find("chord") is not None and pitched_events:
                            pitched_events[-1].append(n)
                        else:
                            pitched_events.append([n])

                    pending_stops = dangling_tie_starts.pop(sv_key, None)
                    if pending_stops:
                        for n in pitched_events[0]:
                            if _pitch_key(n) in pending_stops:
                                _strip_tie(n, "stop")

                    last_pitched_event_by_sv[sv_key] = pitched_events[-1]
                elif graces:
                    for g in graces:
                        p_key = _pitch_key(g)
                        has_stop = any(t.get("type") == "stop" for t in g.findall("tie")) or any(
                            t.get("type") == "stop" for t in g.findall("./notations/tied")
                        )
                        if has_stop:
                            for prev_n in last_pitched_event_by_sv.get(sv_key, ()):
                                if _pitch_key(prev_n) == p_key:
                                    _strip_tie(prev_n, "start")

                        has_start = any(t.get("type") == "start" for t in g.findall("tie")) or any(
                            t.get("type") == "start" for t in g.findall("./notations/tied")
                        )
                        if has_start:
                            dangling_tie_starts.setdefault(sv_key, set()).add(p_key)

                        measure.remove(g)
                        removed_graces += 1

                    affected_staves.add(staff)
                    affected_measures.add(id(measure))
                else:
                    dangling_tie_starts.pop(sv_key, None)
                    last_pitched_event_by_sv.pop(sv_key, None)

            for staff_id in sorted(affected_staves, key=lambda s: int(s) if s.isdigit() else 1):
                has_staff_note = any(
                    ((n.findtext("staff") or "1").strip() or "1") == staff_id
                    for n in measure.findall("note")
                )
                if has_staff_note:
                    continue

                expected_dur = max(1, int(round(divisions * beats * 4 / max(1, beat_type))))
                _insert_whole_measure_rest(measure, expected_dur, staff_id=staff_id)
                inserted_rests += 1

    if removed_graces:
        log.info(
            "Sanitized %d unanchored <grace/> note(s) across %d measure(s) (inserted %d whole-measure rest(s))",
            removed_graces,
            len(affected_measures),
            inserted_rests,
        )
    return root


# TODO(remove after homr>=0.7.2, liebharc/homr#249): temporary shim for homr 0.7.1 spurious empty volta-stop bars (fixed upstream in homr PR #220).
def collapse_empty_volta_stop_measures(root: ET.Element) -> ET.Element:
    """Fold spurious empty volta-stop bars containing only ``<barline>`` with ``<ending type="stop|discontinue">`` into ``prev_m``.

    Intentionally conservative: empty measures carrying ``<repeat>`` or ``<ending type="start">`` are
    not collapsed here and fall through to ``ensure_complete_measures``. Renumbering preserves any
    measure numbers preceding the first collapsed measure (such as ``number="0"`` pickups).
    """
    parts = root.findall("part") or [root]
    for part in parts:
        measures = part.findall("measure")
        if len(measures) < 2:
            continue
        part_id = part.get("id", "P1")
        prev_m = measures[0]
        kept_count = 1
        first_collapsed_idx: Optional[int] = None
        collapsed = 0
        for m in measures[1:]:
            children = list(m)
            if not children or any(ch.tag != "barline" for ch in children):
                prev_m = m
                kept_count += 1
                continue

            stop_ending_el: Optional[ET.Element] = None
            stop_bl_style: Optional[ET.Element] = None
            any_bl_style: Optional[ET.Element] = None
            has_start_or_repeat = False
            for bl in children:
                if bl.find("repeat") is not None:
                    has_start_or_repeat = True
                    break
                bs = bl.find("bar-style")
                if any_bl_style is None and bs is not None:
                    any_bl_style = bs
                for end_el in bl.findall("ending"):
                    etype = (end_el.get("type") or "").strip().lower()
                    if etype == "start":
                        has_start_or_repeat = True
                        break
                    if etype in ("stop", "discontinue") and stop_ending_el is None:
                        stop_ending_el = end_el
                        stop_bl_style = bs
                if has_start_or_repeat:
                    break

            if stop_ending_el is None or has_start_or_repeat:
                prev_m = m
                kept_count += 1
                continue

            ghost_bar_style = stop_bl_style if stop_bl_style is not None else any_bl_style
            prev_right_bl: Optional[ET.Element] = None
            for bl in reversed(prev_m.findall("barline")):
                if (bl.get("location") or "right").strip().lower() != "left":
                    prev_right_bl = bl
                    break
            if prev_right_bl is None:
                prev_right_bl = ET.SubElement(prev_m, "barline", {"location": "right"})

            already_has_stop = any(
                (e.get("type") or "").strip().lower() in ("stop", "discontinue")
                for e in prev_right_bl.findall("ending")
            )
            if not already_has_stop:
                _insert_barline_child_in_order(prev_right_bl, copy.deepcopy(stop_ending_el))
            if prev_right_bl.find("bar-style") is None and ghost_bar_style is not None:
                _insert_barline_child_in_order(prev_right_bl, copy.deepcopy(ghost_bar_style))

            m_num = m.get("number", "?")
            part.remove(m)
            if first_collapsed_idx is None:
                first_collapsed_idx = kept_count
            collapsed += 1
            log.warning(
                "Collapsed spurious empty volta-stop measure %s in part %s into measure %s",
                m_num,
                part_id,
                prev_m.get("number", "?"),
            )

        if collapsed and first_collapsed_idx is not None:
            rem_measures = part.findall("measure")
            prev_num_txt = (
                (rem_measures[first_collapsed_idx - 1].get("number") or "").strip()
                if first_collapsed_idx > 0
                else ""
            )
            next_num = int(prev_num_txt) + 1 if prev_num_txt.isdigit() else first_collapsed_idx + 1
            for offset, rem in enumerate(rem_measures[first_collapsed_idx:]):
                rem.set("number", str(next_num + offset))
    return root


def _part_declared_staves(part: ET.Element) -> int:
    """Return the maximum staff count declared or referenced in ``part`` (minimum 1)."""
    max_staves = 1
    measures = part.findall("measure")
    if not measures and part.tag != "part":
        measures = part.findall(".//measure")
    for m in measures:
        for attrs in m.findall("attributes"):
            st_txt = (attrs.findtext("staves") or "").strip()
            if st_txt.isdigit() and int(st_txt) > max_staves:
                max_staves = int(st_txt)
            for clef in attrs.findall("clef"):
                num_txt = (clef.get("number") or "").strip()
                if num_txt.isdigit() and int(num_txt) > max_staves:
                    max_staves = int(num_txt)
        for note in m.findall("note"):
            s_txt = (note.findtext("staff") or "").strip()
            if s_txt.isdigit() and int(s_txt) > max_staves:
                max_staves = int(s_txt)
    return max_staves


def _normalize_part_staves(part: ET.Element) -> int:
    """Ensure multi-staff parts declare ``<staves>``, ``<part-symbol>``, and clefs on measure 1."""
    max_staves = _part_declared_staves(part)
    measures = part.findall("measure")
    if not measures and part.tag != "part":
        measures = part.findall(".//measure")
    if max_staves <= 1 or not measures:
        return max_staves

    m0 = measures[0]
    m0_attrs = m0.findall("attributes")
    if m0_attrs:
        first_attrs = m0_attrs[0]
    else:
        first_attrs = ET.Element("attributes")
        ins_idx = 1 if len(m0) > 0 and m0[0].tag == "print" else 0
        m0.insert(ins_idx, first_attrs)

    staves_els = [st for a in m0.findall("attributes") for st in a.findall("staves")]
    if staves_els:
        staves_els[0].text = str(max_staves)
        for extra_attr in m0.findall("attributes"):
            for extra_st in list(extra_attr.findall("staves")):
                if extra_st is not staves_els[0]:
                    extra_attr.remove(extra_st)
    else:
        st_el = ET.Element("staves")
        st_el.text = str(max_staves)
        _insert_attr_child_in_order(first_attrs, st_el)

    has_m0_ps = any(a.find("part-symbol") is not None for a in m0.findall("attributes"))
    if not has_m0_ps:
        for m in measures[1:]:
            ps = m.find("./attributes/part-symbol")
            if ps is not None:
                _insert_attr_child_in_order(first_attrs, copy.deepcopy(ps))
                break

    clef_target_attrs = next((a for a in m0.findall("attributes") if a.find("clef") is not None), first_attrs)
    present_clefs: set[str] = set()
    for a in m0.findall("attributes"):
        for c in a.findall("clef"):
            present_clefs.add((c.get("number") or "").strip() or "1")

    for s in range(1, max_staves + 1):
        s_str = str(s)
        if s_str in present_clefs:
            continue
        found_clef: Optional[ET.Element] = None
        for m in measures[1:]:
            for a in m.findall("attributes"):
                for c in a.findall("clef"):
                    c_num = (c.get("number") or "").strip() or "1"
                    if c_num == s_str:
                        found_clef = copy.deepcopy(c)
                        found_clef.set("number", s_str)
                        break
                if found_clef is not None:
                    break
            if found_clef is not None:
                break
        if found_clef is None:
            found_clef = ET.Element("clef", {"number": s_str})
            sign_val, line_val = ("G", "2") if s == 1 else ("F", "4")
            ET.SubElement(found_clef, "sign").text = sign_val
            ET.SubElement(found_clef, "line").text = line_val
        _insert_attr_child_in_order(clef_target_attrs, found_clef)

    for a in list(m0.findall("attributes")):
        if len(a) == 0:
            m0.remove(a)

    for m in measures[1:]:
        for a in list(m.findall("attributes")):
            for tag in ("staves", "part-symbol"):
                for el in list(a.findall(tag)):
                    a.remove(el)
            if len(a) == 0:
                m.remove(a)

    return max_staves


def ensure_complete_measures(root: ET.Element) -> ET.Element:
    """Normalize part staff counts and fill any staff missing notes/rests with whole-measure rests."""
    parts = root.findall("part") or [root]
    filled_staves = 0
    filled_bars = 0

    for part in parts:
        measures = part.findall("measure")
        if not measures and part is root:
            measures = root.findall(".//measure")
        if not measures:
            continue

        part_staves = _normalize_part_staves(part)
        divisions = 1
        beats = 4
        beat_type = 4

        for measure in measures:
            for attr in measure.findall("attributes"):
                d_txt = (attr.findtext("divisions") or "").strip()
                if d_txt.isdigit() and int(d_txt) > 0:
                    divisions = int(d_txt)
                for time_el in attr.findall("time"):
                    b_txt = (time_el.findtext("beats") or "").strip()
                    bt_txt = (time_el.findtext("beat-type") or "").strip()
                    if b_txt.isdigit() and int(b_txt) > 0:
                        beats = int(b_txt)
                    if bt_txt.isdigit() and int(bt_txt) > 0:
                        beat_type = int(bt_txt)

            covered: set[str] = set()
            for note in measure.findall("note"):
                if note.find("grace") is None:
                    covered.add((note.findtext("staff") or "1").strip() or "1")
            for fwd in measure.findall("forward"):
                covered.add((fwd.findtext("staff") or "1").strip() or "1")

            expected_dur = max(1, int(round(divisions * beats * 4 / max(1, beat_type))))
            bar_filled = False
            for s in range(1, part_staves + 1):
                s_id = str(s)
                if s_id not in covered:
                    _insert_whole_measure_rest(measure, expected_dur, staff_id=s_id)
                    filled_staves += 1
                    bar_filled = True
            if bar_filled:
                filled_bars += 1

    if filled_staves:
        log.info(
            "Filled %d missing staff whole-measure rest(s) across %d incomplete measure(s)",
            filled_staves,
            filled_bars,
        )
    return root


def reconcile_part_measure_counts(root: ET.Element) -> ET.Element:
    """Pad shorter ``<part>`` elements with trailing whole-rest measures so all parts share the same measure count."""
    parts = root.findall("part")
    if len(parts) < 2:
        return root

    part_measures = [p.findall("measure") for p in parts]
    counts = [len(ms) for ms in part_measures]
    max_bars = max(counts)
    if min(counts) == max_bars:
        return root

    ref_idx = counts.index(max_bars)
    ref_ts_timeline: list[tuple[str, str]] = []
    ref_ts: tuple[str, str] = ("4", "4")
    for m in part_measures[ref_idx]:
        for t in m.findall("./attributes/time"):
            b = (t.findtext("beats") or "").strip()
            bt = (t.findtext("beat-type") or "").strip()
            if b.isdigit() and bt.isdigit() and int(b) > 0 and int(bt) > 0:
                ref_ts = (b, bt)
        ref_ts_timeline.append(ref_ts)

    for p, ms in zip(parts, part_measures):
        if len(ms) >= max_bars:
            continue
        cur_div = 1
        cur_ts: tuple[str, str] = ("4", "4")
        part_staves = _part_declared_staves(p)
        for m in ms:
            for a in m.findall("attributes"):
                d_txt = (a.findtext("divisions") or "").strip()
                if d_txt.isdigit() and int(d_txt) > 0:
                    cur_div = int(d_txt)
                for t in a.findall("time"):
                    b = (t.findtext("beats") or "").strip()
                    bt = (t.findtext("beat-type") or "").strip()
                    if b.isdigit() and bt.isdigit() and int(b) > 0 and int(bt) > 0:
                        cur_ts = (b, bt)

        actual_count = len(ms)
        for mi in range(actual_count, max_bars):
            target_ts = ref_ts_timeline[mi]
            emit_ts = target_ts if (mi == 0 or target_ts != cur_ts) else None
            emit_div = cur_div if (actual_count == 0 and mi == 0) else None
            b_str, bt_str = target_ts
            expected_dur = max(1, int(round(cur_div * int(b_str) * 4 / max(1, int(bt_str)))))
            p.append(
                _make_whole_rest_measure(
                    str(mi + 1),
                    expected_dur,
                    staves=part_staves,
                    divisions=emit_div,
                    time_sig=emit_ts,
                )
            )
            cur_ts = target_ts

        padded = max_bars - actual_count
        log.warning(
            "Part %s has %d measure(s), expected %d — padded %d trailing whole-rest measure(s)",
            p.get("id", "?"),
            actual_count,
            max_bars,
            padded,
        )

    return root


def sanitize_score(root: ET.Element) -> ET.Element:
    """Fix unclosed tuplets, invalid tremolos, ghost volta bars, incomplete bars, and unpaired slurs for MuseScore 4."""
    for orn in root.findall(".//ornaments"):
        for trem in list(orn.findall("tremolo")):
            orn.remove(trem)

    parts = root.findall("part") or [root]
    for part in parts:
        divisions: Optional[int] = None
        for measure in part.iter("measure"):
            divisions = _sanitize_measure_tuplets(measure, divisions)
    sanitize_dynamics(root)
    sanitize_orphan_grace_notes(root)
    collapse_empty_volta_stop_measures(root)
    reconcile_part_measure_counts(root)
    ensure_complete_measures(root)
    return sanitize_slurs(root)


_Event = list[ET.Element]
"""A main note followed by its ``<chord/>`` notes; they share one onset and one duration."""


class _TupletRun(NamedTuple):
    ratio: tuple[int, int]
    events: list[_Event]


class _Plan(NamedTuple):
    """Best partition of a run suffix: orphan count, beat-distance cost, group count, next index."""

    orphans: int
    cost: float
    groups: int
    next_index: Optional[int]  # None: the first event of the suffix is an orphan

    def key(self) -> tuple[int, float, int]:
        return self.orphans, self.cost, self.groups


def _tm_ratio(note: ET.Element) -> Optional[tuple[int, int]]:
    """Return ``(actual, normal)`` from ``<time-modification>``, or None when absent/invalid/1:1."""
    tm = note.find("time-modification")
    if tm is None:
        return None
    an_txt = (tm.findtext("actual-notes") or "").strip()
    nn_txt = (tm.findtext("normal-notes") or "").strip()
    if an_txt.isdigit() and nn_txt.isdigit():
        actual, normal = int(an_txt), int(nn_txt)
        if actual > 0 and normal > 0 and actual != normal:
            return actual, normal
    return None


def _note_duration(note: ET.Element) -> int:
    txt = (note.findtext("duration") or "").strip()
    return int(txt) if txt.isdigit() else 0


def _dot_factor(dots: int) -> Fraction:
    """Length multiplier for ``dots`` augmentation dots (1 -> 3/2, 2 -> 7/4)."""
    return 2 - Fraction(1, 2**dots)


def _strip_time_mod(note: ET.Element) -> None:
    for tm in list(note.findall("time-modification")):
        note.remove(tm)


def _insert_time_modification(note: ET.Element, tm: ET.Element) -> None:
    """Insert ``tm`` into ``note`` at its MusicXML schema position."""
    ins_idx = len(note)
    for idx, ch in enumerate(list(note)):
        if ch.tag in _NOTE_TAGS_AFTER_TIME_MOD:
            ins_idx = idx
            break
    note.insert(ins_idx, tm)


def _strip_tuplet_marks(note: ET.Element) -> None:
    for nt in note.findall("notations"):
        for tup in list(nt.findall("tuplet")):
            nt.remove(tup)


def _sanitize_measure_tuplets(measure: ET.Element, divisions: Optional[int]) -> Optional[int]:
    """Rebuild tuplet start/stop marks for one measure; return the divisions in effect afterwards.

    Chord notes join their main note as one event. Runs of tuplet events are tracked per
    (voice, staff) and ratio; a plain note, a ratio change or ``<forward>`` ends a run.
    Grace notes never take part in a tuplet.
    """
    m_num = measure.get("number", "?")
    runs: dict[tuple[str, str], _TupletRun] = {}
    last_event: Optional[_Event] = None

    def close(key: tuple[str, str]) -> None:
        run = runs.pop(key, None)
        if run is not None:
            _close_tuplet_run(run.events, run.ratio, divisions, m_num)

    for el in list(measure):
        if el.tag == "attributes":
            d_txt = (el.findtext("divisions") or "").strip()
            if d_txt.isdigit() and int(d_txt) > 0:
                divisions = int(d_txt)
            continue
        if el.tag in ("backup", "forward"):
            last_event = None  # a <chord/> right after a jump cannot belong to the previous note
            if el.tag == "forward":
                voice = (el.findtext("voice") or "").strip()
                for key in [k for k in runs if not voice or k[0] == voice]:
                    close(key)
            continue
        if el.tag != "note":
            continue

        _strip_tuplet_marks(el)

        if el.find("grace") is not None:
            if el.find("time-modification") is not None:
                _strip_time_mod(el)
                log.debug("Measure %s: removed time-modification from grace note", m_num)
            continue

        if el.find("chord") is not None and last_event is not None:
            last_event.append(el)
            if _tm_ratio(last_event[0]) is None and el.find("time-modification") is not None:
                _strip_time_mod(el)
                log.debug("Measure %s: removed stray time-modification from chord note", m_num)
            continue

        last_event = [el]
        key = (
            (el.findtext("voice") or "1").strip(),
            (el.findtext("staff") or "1").strip(),
        )
        ratio = _tm_ratio(el)
        if ratio is None:
            if el.find("time-modification") is not None:
                _strip_time_mod(el)
                log.debug("Measure %s: removed invalid time-modification", m_num)
            close(key)
            continue
        if key in runs and runs[key].ratio != ratio:
            close(key)
        runs.setdefault(key, _TupletRun(ratio, [])).events.append(last_event)

    for key in list(runs):
        close(key)
    return divisions


def _mark_tuplet(group: list[_Event]) -> None:
    for note, kind in ((group[0][0], "start"), (group[-1][0], "stop")):
        nt = note.find("notations")
        if nt is None:
            nt = ET.SubElement(note, "notations")
        ET.SubElement(nt, "tuplet", type=kind)


def _sync_chord_time_mod(event: _Event) -> None:
    """Give every chord note the main note's ``<time-modification>``."""
    main_tm = event[0].find("time-modification")
    if main_tm is None:
        return
    for note in event[1:]:
        _strip_time_mod(note)
        _insert_time_modification(note, copy.deepcopy(main_tm))


def _untuplet(event: _Event, ratio: tuple[int, int]) -> None:
    """Drop tuplet timing from an orphan event, restoring plain durations on every chord note."""
    actual, normal = ratio
    for note in event:
        _strip_time_mod(note)
        dur_el = note.find("duration")
        cur_dur = _note_duration(note)
        if dur_el is not None and cur_dur > 0 and (cur_dur * actual) % normal == 0:
            dur_el.text = str((cur_dur * actual) // normal)


def _unit_candidates(
    events: Sequence[_Event], ratio: tuple[int, int], divisions: Optional[int]
) -> set[Fraction]:
    """Possible untupled base-unit durations (ticks) for a group made of ``events``.

    ``<normal-type>`` (with ``<normal-dot>``) wins when present; otherwise each event's
    undotted note value is a candidate (a dotted value is never a base unit by itself).
    """
    actual, normal = ratio
    main0 = events[0][0]
    normal_type = (main0.findtext("time-modification/normal-type") or "").strip()
    if normal_type in TYPE_TO_QUARTERS and divisions:
        dots = len(main0.findall("time-modification/normal-dot"))
        return {TYPE_TO_QUARTERS[normal_type] * divisions * _dot_factor(dots)}
    cands: set[Fraction] = set()
    for ev in events:
        main = ev[0]
        n_type = (main.findtext("type") or "").strip()
        if n_type in TYPE_TO_QUARTERS and divisions:
            cands.add(TYPE_TO_QUARTERS[n_type] * divisions)
            continue
        dur = _note_duration(main)
        if dur > 0:
            cands.add(Fraction(dur * actual, normal) / _dot_factor(len(main.findall("dot"))))
    return cands


def _group_cost(span: Fraction, divisions: Optional[int]) -> float:
    """Distance (in octaves of length) from one quarter-note beat; 0 when divisions are unknown."""
    if not divisions or span <= 0:
        return 0.0
    return abs(math.log2(span / divisions))


def _close_tuplet_run(
    run: list[_Event], ratio: tuple[int, int], divisions: Optional[int], m_num: str = "?"
) -> None:
    """Split a run of same-ratio tuplet events into complete groups and mark them.

    A group has at least two events and a real length of ``normal * unit`` for one of its
    candidate units. Dynamic programming picks the partition with the fewest orphan events,
    then groups closest to one beat, then the fewest groups. Orphan events become plain notes.
    """
    normal = ratio[1]
    n = len(run)
    durs = [_note_duration(ev[0]) for ev in run]
    best: list[_Plan] = [_Plan(0, 0.0, 0, None)] * (n + 1)
    for i in range(n - 1, -1, -1):
        rest = best[i + 1]
        choice = _Plan(rest.orphans + 1, rest.cost, rest.groups, None)
        total = durs[i]
        for j in range(i + 1, n):
            total += durs[j]
            for unit in _unit_candidates(run[i : j + 1], ratio, divisions):
                span = unit * normal
                if total != span:
                    continue
                after = best[j + 1]
                cand = _Plan(after.orphans, after.cost + _group_cost(span, divisions), after.groups + 1, j + 1)
                if cand.key() < choice.key():
                    choice = cand
        best[i] = choice

    i = 0
    while i < n:
        nxt = best[i].next_index
        if nxt is None:
            log.debug("Measure %s: removed orphan %d:%d tuplet timing from 1 event", m_num, *ratio)
            _untuplet(run[i], ratio)
            i += 1
            continue
        group = run[i:nxt]
        for ev in group:
            _sync_chord_time_mod(ev)
        _mark_tuplet(group)
        i = nxt


def strip_layout_breaks(
    root: ET.Element,
    *,
    preserve_measure_indices: Optional[set[int]] = None,
) -> ET.Element:
    """Remove forced <print new-system=... / new-page=...> breaks except preserved section starts."""
    if not preserve_measure_indices:
        for measure in root.findall(".//measure"):
            for pr in list(measure.findall("print")):
                pr.attrib.pop("new-system", None)
                pr.attrib.pop("new-page", None)
                if not pr.attrib and len(pr) == 0:
                    measure.remove(pr)
        return root

    for part in root.findall("part"):
        for mi, measure in enumerate(part.findall("measure")):
            if mi > 0 and mi in preserve_measure_indices:
                prints = list(measure.findall("print"))
                if prints:
                    prints[0].attrib.pop("new-page", None)
                    prints[0].set("new-system", "yes")
                    for extra_pr in prints[1:]:
                        extra_pr.attrib.pop("new-system", None)
                        extra_pr.attrib.pop("new-page", None)
                        if not extra_pr.attrib and len(extra_pr) == 0:
                            measure.remove(extra_pr)
                else:
                    measure.insert(0, ET.Element("print", {"new-system": "yes"}))
            else:
                for pr in list(measure.findall("print")):
                    pr.attrib.pop("new-system", None)
                    pr.attrib.pop("new-page", None)
                    if not pr.attrib and len(pr) == 0:
                        measure.remove(pr)
    return root


def read_score(path: Path) -> ET.Element:
    """Return the sanitized <score-partwise> root of a .mxl or .musicxml/.xml file."""
    path = Path(path)
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path) as z:
            container = ET.fromstring(z.read("META-INF/container.xml"))
            rootfile = container.find(".//{*}rootfile")
            if rootfile is None:
                raise MergeError(f"{path}: no rootfile in container.xml")
            root = ET.fromstring(z.read(rootfile.get("full-path")))
    else:
        root = ET.parse(path).getroot()
    if root.tag != "score-partwise":
        raise MergeError(f"{path}: unsupported root <{root.tag}> (only score-partwise)")
    return sanitize_score(root)


def _movement_title(root: ET.Element, index: int) -> str:
    for xp in ("movement-title", "work/work-title"):
        el = root.find(xp)
        if el is not None and (el.text or "").strip():
            return el.text.strip()
    return f"Page {index}"


def _mark_movement_start(measure: ET.Element, title: str, new_page: bool) -> None:
    pos = 0
    if new_page:
        measure.insert(0, ET.Element("print", {"new-page": "yes"}))
        pos = 1
    for i, child in enumerate(list(measure)):
        if child.tag == "attributes":
            pos = i + 1
            break
    direction = ET.Element("direction", {"placement": "above"})
    words = ET.SubElement(ET.SubElement(direction, "direction-type"), "words",
                          {"font-weight": "bold", "font-size": "14"})
    words.text = title
    measure.insert(pos, direction)


def transpose_score(root: ET.Element, semitones: int) -> ET.Element:
    """Shift all <pitch> elements and <key><fifths> signatures by ``semitones``."""
    if semitones == 0:
        return root

    for pitch in root.findall(".//note/pitch"):
        step_el = pitch.find("step")
        oct_el = pitch.find("octave")
        if step_el is None or oct_el is None or not step_el.text or not oct_el.text:
            continue
        step = step_el.text.strip().upper()
        if step not in _STEP_TO_SEMITONE:
            continue
        octave = int(oct_el.text.strip())
        alter_el = pitch.find("alter")
        alter = int(round(float(alter_el.text.strip()))) if (alter_el is not None and alter_el.text) else 0

        midi = (octave + 1) * 12 + _STEP_TO_SEMITONE[step] + alter + semitones
        new_octave = (midi // 12) - 1
        new_step, new_alter = _SEMITONE_TO_STEP_ALTER[midi % 12]
        step_el.text = new_step
        oct_el.text = str(new_octave)
        if new_alter == 0:
            if alter_el is not None:
                pitch.remove(alter_el)
        else:
            if alter_el is None:
                alter_el = ET.Element("alter")
                # MusicXML order inside <pitch>: step, alter, octave
                idx = list(pitch).index(step_el) + 1
                pitch.insert(idx, alter_el)
            alter_el.text = str(new_alter)

    shift_fifths = _SEMITONE_FIFTHS_SHIFT[semitones % 12]
    if shift_fifths != 0:
        for fifths_el in root.findall(".//attributes/key/fifths"):
            if fifths_el.text and fifths_el.text.strip().lstrip("+-").isdigit():
                val = int(fifths_el.text.strip()) + shift_fifths
                while val > 6:
                    val -= 12
                while val < -6:
                    val += 12
                fifths_el.text = str(val)
    return root


def apply_clef_override(root: ET.Element, clef_override: str) -> ET.Element:
    """Force the primary staff clef across the score ('treble', 'bass', 'alto', 'tenor')."""
    key = (clef_override or "auto").strip().lower()
    if key == "auto" or key not in _CLEF_MAP:
        return root
    sign_val, line_val = _CLEF_MAP[key]
    parts = root.findall("part") or [root]
    removed_mid_score = 0

    for part in parts:
        measures = part.findall("measure")
        if not measures and part is root:
            measures = root.findall(".//measure")
        if not measures:
            continue

        m1 = measures[0]
        primary_clefs_m1: list[tuple[ET.Element, ET.Element]] = []
        for attrs in m1.findall("attributes"):
            for clef_el in attrs.findall("clef"):
                if clef_el.get("number") in (None, "1"):
                    primary_clefs_m1.append((attrs, clef_el))

        if primary_clefs_m1:
            _first_attrs, first_clef = primary_clefs_m1[0]
            sign_el = first_clef.find("sign")
            if sign_el is None:
                sign_el = ET.SubElement(first_clef, "sign")
            sign_el.text = sign_val
            line_el = first_clef.find("line")
            if line_el is None:
                line_el = ET.SubElement(first_clef, "line")
            line_el.text = line_val

            for attrs_el, dup_clef in primary_clefs_m1[1:]:
                attrs_el.remove(dup_clef)
                removed_mid_score += 1
                if len(attrs_el) == 0:
                    m1.remove(attrs_el)
        else:
            first_attr = m1.find("attributes")
            if first_attr is None:
                first_attr = ET.Element("attributes")
                insert_idx = 1 if len(m1) > 0 and m1[0].tag == "print" else 0
                m1.insert(insert_idx, first_attr)
            c_el = ET.Element("clef")
            ET.SubElement(c_el, "sign").text = sign_val
            ET.SubElement(c_el, "line").text = line_val
            attr_insert_idx = len(first_attr)
            for idx, ch in enumerate(first_attr):
                if ch.tag in ("staff-details", "transpose", "directive", "measure-style"):
                    attr_insert_idx = idx
                    break
            first_attr.insert(attr_insert_idx, c_el)

        for measure in measures[1:]:
            for attrs in list(measure.findall("attributes")):
                for clef_el in list(attrs.findall("clef")):
                    if clef_el.get("number") in (None, "1"):
                        attrs.remove(clef_el)
                        removed_mid_score += 1
                if len(attrs) == 0:
                    measure.remove(attrs)

    if removed_mid_score:
        log.info(
            "Applied clef override %s (%s/%s): removed %d mid-score clef change(s)",
            key,
            sign_val,
            line_val,
            removed_mid_score,
        )
    return root


def extract_part_initial_clef(part: Optional[ET.Element]) -> Optional[tuple[str, str]]:
    """Return the first primary ``(sign, line)`` clef declared in ``part``, or ``None``."""
    if part is None:
        return None
    for attr in part.findall("./measure/attributes"):
        for c_el in attr.findall("clef"):
            if c_el.get("number") in (None, "1"):
                sign = (c_el.findtext("sign") or "").strip()
                line = (c_el.findtext("line") or "").strip()
                if sign and line:
                    return (sign, line)
    return None


def _extract_first_clef(root: ET.Element, part_id: str) -> Optional[tuple[str, str]]:
    part = root.find(f"./part[@id='{part_id}']")
    return extract_part_initial_clef(part)


def set_score_part_instrument(
    score_part: ET.Element,
    instrument_name: str,
    *,
    abbreviation: Optional[str] = None,
    clef: Optional[tuple[str, str]] = None,
    pitched_channel_index: int = 0,
    section_strings: bool = False,
) -> tuple[InstrumentPlaybackProfile, bool]:
    """Write consistent ``<part-name>``, ``<part-abbreviation>``, ``<score-instrument>``, and ``<midi-instrument>``."""
    from .fullscore.instruments import InstrumentPlaybackProfile, abbreviate_instrument_name

    inst = instrument_name.strip()
    raw_abbr = abbreviation.strip() if abbreviation and abbreviation.strip() else abbreviate_instrument_name(inst)
    eff_abbr = re.sub(r"\.{2,}", ".", raw_abbr)
    resolved = resolve_instrument(
        inst,
        clef=clef,
        section_strings=section_strings,
        abbreviation=eff_abbr or None,
    )
    apply_to_score_part(
        score_part,
        resolved,
        pitched_channel_index=pitched_channel_index,
    )
    return InstrumentPlaybackProfile.from_resolved(resolved), resolved.is_unpitched


def is_homr_default_voice(score_part: ET.Element) -> bool:
    """Return True if ``score_part`` is homr's uncustomized single-staff ``Voice`` placeholder."""
    part_name = (score_part.findtext("part-name") or "").strip().lower()
    if part_name != "voice":
        return False
    sound_id = (score_part.findtext("./score-instrument/instrument-sound") or "").strip().lower()
    midi_prog = (score_part.findtext("./midi-instrument/midi-program") or "").strip()
    return sound_id in ("", "voice") and midi_prog in ("", "54")


def sync_part_transpose(
    part: Optional[ET.Element],
    profile: InstrumentPlaybackProfile,
) -> bool:
    """Write or clear ``<transpose>`` in ``part``'s first measure ``<attributes>`` for playback."""
    return _lib_sync_part_transpose(
        part,
        Transposition(
            diatonic=profile.diatonic,
            chromatic=profile.chromatic,
            octave_change=profile.octave_change,
            fifths_shift=profile.fifths_shift,
        ),
    )


def normalize_default_instruments(root: ET.Element) -> int:
    """Replace any uncustomized homr ``Voice`` placeholder parts with ``Piano`` (program 1)."""
    normalized = 0
    pitched_i = 0
    for sp in root.findall("./part-list/score-part"):
        part_id = sp.get("id", "")
        if is_homr_default_voice(sp):
            clef = _extract_first_clef(root, part_id) if part_id else None
            profile, _ = set_score_part_instrument(
                sp,
                "Piano",
                abbreviation="Pno.",
                clef=clef,
                pitched_channel_index=pitched_i,
            )
            if part_id:
                sync_part_transpose(root.find(f"./part[@id='{part_id}']"), profile)
            normalized += 1
            pitched_i += 1
        else:
            pname = (sp.findtext("part-name") or "").strip()
            if not is_unpitched_percussion_label(pname):
                pitched_i += 1
    if normalized:
        log.info("Replaced %d uncustomized default 'Voice' part(s) with 'Piano' (keyboard.piano)", normalized)
    return normalized


_PERC_STEP_IDX: dict[str, int] = {
    "C": 0,
    "D": 1,
    "E": 2,
    "F": 3,
    "G": 4,
    "A": 5,
    "B": 6,
}
_PERC_STEPS: tuple[str, ...] = ("C", "D", "E", "F", "G", "A", "B")
_CLEF_BOTTOM_DIATONIC: dict[tuple[str, str], int] = {
    ("G", "2"): 30,  # E4
    ("F", "4"): 18,  # G2
    ("C", "3"): 24,  # F3
    ("C", "4"): 22,  # D3
    ("C", "1"): 28,  # C4
    ("C", "2"): 26,  # A3
}


def normalize_unpitched_percussion_part(
    score_part: Optional[ET.Element],
    part: Optional[ET.Element],
    inst_name: str = "",
) -> int:
    """Normalize an unpitched percussion part to percussion clef, zero key flats, and ``<unpitched>`` notes.

    Preserves each note's visual staff position (line/space) computed against the raw clef
    ``homr`` guessed for that measure, then maps it to canonical treble-staff display coordinates
    (bottom line = E4 = diatonic index 30) under ``<clef><sign>percussion</sign><line>2</line></clef>``.
    """
    del score_part  # Metadata/channel-10 handled by set_score_part_instrument
    if part is None:
        return 0
    measures = part.findall("measure")
    if not measures:
        return 0

    cur_clef: tuple[str, str] = ("G", "2")
    converted = 0
    clef_flips_removed = 0

    for mi, measure in enumerate(measures):
        # 1. Track raw clef BEFORE normalizing attributes so visual staff positions stay accurate
        for attrs in measure.findall("attributes"):
            for c_el in attrs.findall("clef"):
                if c_el.get("number") in (None, "1"):
                    sign = (c_el.findtext("sign") or "").strip()
                    line = (c_el.findtext("line") or "").strip()
                    if sign and line:
                        cur_clef = (sign, line)

        bottom_diatonic = (
            30
            if cur_clef[0].lower() == "percussion"
            else _CLEF_BOTTOM_DIATONIC.get(cur_clef, 30)
        )

        # 2. Convert <pitch> notes to <unpitched> preserving staff line/space, strip <accidental>
        for note in measure.findall("note"):
            if note.find("rest") is not None:
                continue
            for acc in list(note.findall("accidental")):
                note.remove(acc)
            pitch_el = note.find("pitch")
            if pitch_el is None:
                continue
            step = (pitch_el.findtext("step") or "").strip().upper()
            oct_txt = (pitch_el.findtext("octave") or "").strip()
            if step not in _PERC_STEP_IDX or not oct_txt.lstrip("+-").isdigit():
                continue
            octave = int(oct_txt)
            pos = max(-4, min(12, (octave * 7 + _PERC_STEP_IDX[step]) - bottom_diatonic))
            canon = 30 + pos
            d_oct, d_step_i = divmod(canon, 7)
            d_step = _PERC_STEPS[d_step_i]

            unpitched = ET.Element("unpitched")
            ET.SubElement(unpitched, "display-step").text = d_step
            ET.SubElement(unpitched, "display-octave").text = str(d_oct)
            p_idx = list(note).index(pitch_el)
            note.remove(pitch_el)
            note.insert(p_idx, unpitched)
            converted += 1

        # 3. Normalize measure attributes: Measure 1 -> fifths=0 + percussion/2; Measure 2..N -> strip key & clef
        if mi == 0:
            all_attrs = list(measure.findall("attributes"))
            if all_attrs:
                attrs = all_attrs[0]
                for extra_attr in all_attrs[1:]:
                    for old_k in list(extra_attr.findall("key")):
                        extra_attr.remove(old_k)
                    for old_c in list(extra_attr.findall("clef")):
                        extra_attr.remove(old_c)
                        clef_flips_removed += 1
                    if len(extra_attr) == 0:
                        measure.remove(extra_attr)
            else:
                attrs = ET.Element("attributes")
                ins_m = 0
                for idx, ch in enumerate(list(measure)):
                    if ch.tag == "print":
                        ins_m = idx + 1
                    else:
                        break
                measure.insert(ins_m, attrs)

            keys = list(attrs.findall("key"))
            if keys:
                for extra_k in keys[1:]:
                    attrs.remove(extra_k)
                f_el = keys[0].find("fifths")
                if f_el is None:
                    f_el = ET.SubElement(keys[0], "fifths")
                f_el.text = "0"
            else:
                key_el = ET.Element("key")
                ET.SubElement(key_el, "fifths").text = "0"
                k_idx = 0
                for idx, ch in enumerate(list(attrs)):
                    if ch.tag in ("footnote", "level", "divisions"):
                        k_idx = idx + 1
                attrs.insert(k_idx, key_el)

            clefs = [c for c in attrs.findall("clef") if c.get("number") in (None, "1")]
            if clefs:
                for extra_c in clefs[1:]:
                    attrs.remove(extra_c)
                c_el = clefs[0]
                s_el = c_el.find("sign")
                if s_el is None:
                    s_el = ET.SubElement(c_el, "sign")
                s_el.text = "percussion"
                l_el = c_el.find("line")
                if l_el is None:
                    l_el = ET.SubElement(c_el, "line")
                l_el.text = "2"
            else:
                c_el = ET.Element("clef", number="1")
                ET.SubElement(c_el, "sign").text = "percussion"
                ET.SubElement(c_el, "line").text = "2"
                c_idx = len(attrs)
                for idx, ch in enumerate(list(attrs)):
                    if ch.tag in ("staff-details", "transpose", "directive", "measure-style"):
                        c_idx = idx
                        break
                attrs.insert(c_idx, c_el)
        else:
            for attrs in list(measure.findall("attributes")):
                for old_k in list(attrs.findall("key")):
                    attrs.remove(old_k)
                for old_c in list(attrs.findall("clef")):
                    attrs.remove(old_c)
                    clef_flips_removed += 1
                if len(attrs) == 0:
                    measure.remove(attrs)

    if converted or clef_flips_removed:
        log.info(
            "Normalized unpitched percussion %s (%s): converted %d note(s) to <unpitched>, removed %d spurious clef change(s)",
            part.get("id", "?"),
            inst_name or "percussion",
            converted,
            clef_flips_removed,
        )
    return converted


def apply_instrument_override(root: ET.Element, instrument_name: str) -> ET.Element:
    """Set ``<part-name>``, ``<part-abbreviation>``, ``<instrument-name>``, ``<instrument-sound>``, and MIDI."""
    inst = (instrument_name or "auto").strip()
    if not inst or inst.lower() == "auto":
        return root
    pitched_i = 0
    for idx, sp in enumerate(root.findall("./part-list/score-part")):
        part_id = sp.get("id", f"P{idx + 1}")
        clef = _extract_first_clef(root, part_id)
        profile, is_perc = set_score_part_instrument(
            sp,
            inst,
            clef=clef,
            pitched_channel_index=pitched_i,
        )
        part_el = root.find(f"./part[@id='{part_id}']")
        sync_part_transpose(part_el, profile)
        if is_perc and part_el is not None:
            normalize_unpitched_percussion_part(sp, part_el, inst)
        if not is_perc:
            pitched_i += 1
        log.info(
            "Applied instrument override on %s: name=%r sound=%s midi_program=%s",
            part_id,
            inst,
            profile.sound_id,
            "perc-ch10" if is_perc else profile.midi_program,
        )
    return root


def _fifths_to_key_alters(fifths: int) -> dict[str, int]:
    """Return diatonic step alterations (``-1``, ``0``, ``+1``) implied by ``fifths``."""
    alters = {step: 0 for step in "CDEFGAB"}
    wf = ((fifths + 6) % 12) - 6
    if wf > 0:
        for step in _SHARP_ORDER[: min(7, wf)]:
            alters[step] = 1
    elif wf < 0:
        for step in _FLAT_ORDER[: min(7, -wf)]:
            alters[step] = -1
    return alters


def add_courtesy_accidentals(root: ET.Element) -> int:
    """Emit cautionary ``<accidental>`` tags when a note returns to the key signature after an alteration."""
    added = 0
    for part in root.findall("part"):
        key_alters = _fifths_to_key_alters(0)
        prev_altered: set[tuple[str, str]] = set()
        for mi, measure in enumerate(part.findall("measure")):
            if mi > 0 and has_section_heading(measure):
                prev_altered.clear()
            fifths_txt = measure.findtext("./attributes/key/fifths")
            if fifths_txt is not None and fifths_txt.strip().lstrip("+-").isdigit():
                key_alters = _fifths_to_key_alters(int(fifths_txt.strip()))
                if mi > 0:
                    prev_altered.clear()

            cur_altered: set[tuple[str, str]] = set()
            seen_in_bar: set[tuple[str, str]] = set()
            for note in measure.findall("note"):
                if note.find("rest") is not None:
                    continue
                pitch = note.find("pitch")
                if pitch is None:
                    continue
                step = (pitch.findtext("step") or "").strip().upper()
                octave = (pitch.findtext("octave") or "").strip()
                if step not in key_alters or not octave:
                    continue
                alter_txt = (pitch.findtext("alter") or "").strip()
                try:
                    alter = int(round(float(alter_txt))) if alter_txt else 0
                except ValueError:
                    alter = 0

                key = (step, octave)
                expected = key_alters[step]
                is_tie_stop = any(t.get("type") == "stop" for t in note.findall("tie"))
                if alter != expected:
                    cur_altered.add(key)
                elif key in prev_altered and key not in seen_in_bar and not is_tie_stop and note.find("accidental") is None:
                    acc_name = _ALTER_TO_ACCIDENTAL.get(alter)
                    if acc_name:
                        acc_el = ET.Element("accidental", {"cautionary": "yes"})
                        acc_el.text = acc_name
                        ins_idx = len(note)
                        for idx, ch in enumerate(list(note)):
                            if ch.tag in _NOTE_AFTER_ACCIDENTAL:
                                ins_idx = idx
                                break
                        note.insert(ins_idx, acc_el)
                        added += 1
                seen_in_bar.add(key)
            prev_altered = cur_altered
    if added:
        log.info("Added %d courtesy <accidental cautionary='yes'> tag(s) across score", added)
    return added


def _plain_visual_ticks(note: ET.Element, div: int) -> Optional[int]:
    """Compute untupled tick duration from explicit ``<type>`` and ``<dot>`` elements."""
    note_type = (note.findtext("type") or "").strip()
    base_q = TYPE_TO_QUARTERS.get(note_type)
    if base_q is None:
        return None
    dots = len(note.findall("dot"))
    if dots == 0:
        dot_mult = Fraction(1)
    elif dots == 1:
        dot_mult = Fraction(3, 2)
    elif dots == 2:
        dot_mult = Fraction(7, 4)
    else:
        return None
    vis_frac = base_q * dot_mult * max(1, div)
    if vis_frac.denominator != 1 or vis_frac <= 0:
        return None
    return int(vis_frac)


def _group_voice_notes(measure: ET.Element) -> dict[str, list[list[ET.Element]]]:
    """Group non-grace notes by ``<voice>``, keeping chord tones grouped with their primary note."""
    voice_groups: dict[str, list[list[ET.Element]]] = {}
    for note in measure.findall("note"):
        if note.find("grace") is not None:
            continue
        voice = (note.findtext("voice") or "1").strip() or "1"
        if note.find("chord") is not None:
            groups = voice_groups.get(voice)
            if groups:
                groups[-1].append(note)
        else:
            voice_groups.setdefault(voice, []).append([note])
    return voice_groups


def _sync_backup_durations(
    measure: ET.Element,
    old_span_by_voice: dict[str, int],
    delta_by_voice: dict[str, int],
) -> None:
    """Keep a ``<backup>`` aligned if it backs up directly over a duration-repaired voice span."""
    if not delta_by_voice or measure.find("backup") is None:
        return
    last_voice: Optional[str] = None
    for ch in measure:
        if ch.tag == "note" and ch.find("grace") is None:
            last_voice = (ch.findtext("voice") or "1").strip() or "1"
        elif ch.tag == "backup" and last_voice in delta_by_voice:
            b_dur_el = ch.find("duration")
            if b_dur_el is not None and (b_dur_el.text or "").strip().isdigit():
                b_val = int(b_dur_el.text.strip())
                if b_val == old_span_by_voice[last_voice]:
                    b_dur_el.text = str(b_val + delta_by_voice[last_voice])


def repair_spurious_tuplets(
    measure: ET.Element,
    expected_dur: int,
    div: int,
    time_sig: tuple[str, str],
) -> bool:
    """Remove spurious OMR ``3:2`` tuplets when un-tupling brings an underfull voice to bar length.

    Legitimate full-measure tuplets (``cur_span >= expected_dur``) are never modified.
    """
    if expected_dur <= 0:
        return False
    notes = measure.findall("note")
    if not notes or all(n.find("rest") is not None for n in notes):
        return False
    if not any(n.find("time-modification") is not None for n in notes):
        return False

    b_str, bt_str = time_sig
    is_compound = (
        b_str.isdigit()
        and bt_str.isdigit()
        and int(bt_str) == 8
        and int(b_str) >= 6
        and int(b_str) % 3 == 0
    )

    voice_groups = _group_voice_notes(measure)

    changed = False
    old_span_by_voice: dict[str, int] = {}
    delta_by_voice: dict[str, int] = {}
    m_num = measure.get("number", "?")

    for voice, groups in voice_groups.items():
        cur_span = 0
        untupled_span = 0
        candidates: list[tuple[list[ET.Element], int]] = []

        for grp in groups:
            prim = grp[0]
            dur_txt = (prim.findtext("duration") or "").strip()
            cur_dur = int(dur_txt) if dur_txt.isdigit() else 0
            cur_span += cur_dur

            tm = prim.find("time-modification")
            new_dur: Optional[int] = None
            if tm is not None:
                an_txt = (tm.findtext("actual-notes") or "").strip()
                nn_txt = (tm.findtext("normal-notes") or "").strip()
                if an_txt.isdigit() and nn_txt.isdigit():
                    actual, normal = int(an_txt), int(nn_txt)
                    if actual > normal > 0:
                        vis = _plain_visual_ticks(prim, div)
                        if vis is not None and vis > cur_dur:
                            new_dur = vis
                        elif cur_dur > 0 and (cur_dur * actual) % normal == 0:
                            scaled = (cur_dur * actual) // normal
                            if scaled > cur_dur:
                                new_dur = scaled
            if new_dur is not None:
                untupled_span += new_dur
                candidates.append((grp, new_dur))
            else:
                untupled_span += cur_dur

        old_span_by_voice[voice] = cur_span
        if not candidates or cur_span >= expected_dur:
            continue

        case_a = cur_span < untupled_span <= expected_dur
        case_b = (
            is_compound
            and untupled_span > expected_dur
            and abs(untupled_span - expected_dur) < abs(cur_span - expected_dur)
            and (untupled_span - expected_dur) <= max(1, div)
        )
        if not (case_a or case_b):
            continue

        repaired_notes = 0
        for grp, new_dur in candidates:
            for n in grp:
                for tm in list(n.findall("time-modification")):
                    n.remove(tm)
                for nt in list(n.findall("notations")):
                    for tup in list(nt.findall("tuplet")):
                        nt.remove(tup)
                    if len(nt) == 0:
                        n.remove(nt)
                dur_el = n.find("duration")
                if dur_el is not None:
                    dur_el.text = str(new_dur)
                repaired_notes += 1

        delta_by_voice[voice] = untupled_span - cur_span
        changed = True
        log.debug(
            "Repaired %d spurious tuplet note(s) in measure %s voice %s (%d -> %d ticks, expected=%d, ts=%s/%s)",
            repaired_notes,
            m_num,
            voice,
            cur_span,
            untupled_span,
            expected_dur,
            b_str,
            bt_str,
        )

    _sync_backup_durations(measure, old_span_by_voice, delta_by_voice)
    return changed


_TRIPLET_EXCESS_MAP: dict[Fraction, tuple[str, Fraction]] = {
    Fraction(1, 4): ("16th", Fraction(1, 4)),
    Fraction(1, 2): ("eighth", Fraction(1, 2)),
    Fraction(1, 1): ("quarter", Fraction(1, 1)),
}


def _scale_part_divisions(part: ET.Element, factor: int, divs: list[int]) -> None:
    """Multiply all ``<divisions>`` and integer ``<duration>`` values in ``part`` by ``factor``."""
    if factor <= 1:
        return
    part_measures = part.findall("measure")
    had_divisions = False
    for m in part_measures:
        for attrs in m.findall("attributes"):
            d_el = attrs.find("divisions")
            if d_el is not None and (d_el.text or "").strip().isdigit():
                d_el.text = str(int(d_el.text.strip()) * factor)
                had_divisions = True
        for tag in ("note", "backup", "forward"):
            for el in m.findall(tag):
                dur_el = el.find("duration")
                if dur_el is not None and (dur_el.text or "").strip().isdigit():
                    dur_el.text = str(int(dur_el.text.strip()) * factor)
    if not had_divisions and part_measures:
        first_attrs = part_measures[0].find("attributes")
        if first_attrs is None:
            first_attrs = ET.Element("attributes")
            part_measures[0].insert(0, first_attrs)
        base_div = divs[0] if divs else 4
        d_el = ET.Element("divisions")
        d_el.text = str(base_div * factor)
        first_attrs.insert(0, d_el)
    divs[:] = [d * factor for d in divs]
    log.debug("Scaled divisions by x%d on part %s", factor, part.get("id", "P1"))


def _insert_triplet_time_modification(note: ET.Element) -> None:
    """Attach a ``3:2`` ``<time-modification>`` element to ``note`` in schema order."""
    tm = ET.Element("time-modification")
    ET.SubElement(tm, "actual-notes").text = "3"
    ET.SubElement(tm, "normal-notes").text = "2"
    _insert_time_modification(note, tm)


def _is_contiguous_beam_triplet(win: Sequence[Sequence[ET.Element]]) -> bool:
    """Return True when a 3-note window carries a self-contained primary beam (begin, continue, end)."""
    b0 = (win[0][0].findtext("./beam[@number='1']") or "").strip().lower()
    b1 = (win[1][0].findtext("./beam[@number='1']") or "").strip().lower()
    b2 = (win[2][0].findtext("./beam[@number='1']") or "").strip().lower()
    return (b0, b1, b2) == ("begin", "continue", "end")


def repair_missing_triplets(
    part: ET.Element,
    measures: Sequence[ET.Element],
    divs: list[int],
    inferred: Sequence[tuple[str, str]],
) -> int:
    """Detect unambiguous overfull measures missing ``3:2`` triplet markup and restore triplet timing."""
    repaired_bars = 0
    for mi, measure in enumerate(measures):
        notes = measure.findall("note")
        if not notes or all(n.find("rest") is not None for n in notes):
            continue
        b, bt = inferred[mi]
        expected_q = Fraction(int(b) * 4, max(1, int(bt)))
        voice_groups = _group_voice_notes(measure)
        old_span_by_voice: dict[str, int] = {}
        delta_by_voice: dict[str, int] = {}
        m_num = measure.get("number", str(mi + 1))
        m_repaired = False

        for voice, groups in voice_groups.items():
            if len(groups) < 3:
                continue
            cur_span = 0
            for grp in groups:
                d_txt = (grp[0].findtext("duration") or "").strip()
                cur_span += int(d_txt) if d_txt.isdigit() else 0
            old_span_by_voice[voice] = cur_span
            div = max(1, divs[mi])
            excess_q = Fraction(cur_span, div) - expected_q
            spec = _TRIPLET_EXCESS_MAP.get(excess_q)
            if spec is None:
                continue
            target_type, plain_note_q = spec

            windows: list[list[list[ET.Element]]] = []
            for idx in range(len(groups) - 2):
                win = groups[idx : idx + 3]
                ok = True
                for grp in win:
                    prim = grp[0]
                    d_txt = (prim.findtext("duration") or "").strip()
                    if (
                        prim.find("rest") is not None
                        or prim.find("time-modification") is not None
                        or prim.find("dot") is not None
                        or (prim.findtext("type") or "").strip() != target_type
                        or not d_txt.isdigit()
                        or Fraction(int(d_txt), div) != plain_note_q
                    ):
                        ok = False
                        break
                if ok:
                    windows.append(win)

            if len(windows) > 1 and target_type in ("eighth", "16th"):
                beamed = [w for w in windows if _is_contiguous_beam_triplet(w)]
                if beamed:
                    windows = beamed

            if len(windows) != 1:
                continue

            win = windows[0]
            plain_ticks_frac = plain_note_q * divs[mi]
            if plain_ticks_frac.denominator != 1 or (int(plain_ticks_frac) * 2) % 3 != 0:
                _scale_part_divisions(part, 3, divs)
                cur_span *= 3
                for k in list(old_span_by_voice):
                    old_span_by_voice[k] *= 3
                for k in list(delta_by_voice):
                    delta_by_voice[k] *= 3

            plain_ticks = int(plain_note_q * divs[mi])
            new_ticks = (plain_ticks * 2) // 3
            for grp in win:
                for n in grp:
                    dur_el = n.find("duration")
                    if dur_el is not None:
                        dur_el.text = str(new_ticks)
                    _insert_triplet_time_modification(n)

            nt0 = win[0][0].find("notations")
            if nt0 is None:
                nt0 = ET.SubElement(win[0][0], "notations")
            ET.SubElement(nt0, "tuplet", type="start")
            nt2 = win[2][0].find("notations")
            if nt2 is None:
                nt2 = ET.SubElement(win[2][0], "notations")
            ET.SubElement(nt2, "tuplet", type="stop")

            new_span = cur_span - 3 * (plain_ticks - new_ticks)
            delta_by_voice[voice] = new_span - cur_span
            m_repaired = True
            log.debug(
                "Repaired missing 3:2 %s triplet in measure %s voice %s (%d -> %d ticks, div=%d, ts=%s/%s)",
                target_type,
                m_num,
                voice,
                cur_span,
                new_span,
                divs[mi],
                b,
                bt,
            )

        _sync_backup_durations(measure, old_span_by_voice, delta_by_voice)
        if m_repaired:
            repaired_bars += 1

    if repaired_bars:
        log.info(
            "Repaired missing 3:2 triplet(s) in %d measure(s) on %s",
            repaired_bars,
            part.get("id", "P1"),
        )
    return repaired_bars


def _quarter_duration_to_time_sig(
    q: Fraction,
    preferred_beat_type: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    if preferred_beat_type == "8" and (q * 2).denominator == 1 and int(q * 2) in (3, 5, 6, 7, 9, 12):
        return (str(int(q * 2)), "8")
    if preferred_beat_type == "2" and (q / 2).denominator == 1 and int(q / 2) in (2, 3, 4):
        return (str(int(q / 2)), "2")
    if q.denominator == 1 and 2 <= int(q) <= 6:
        return (str(int(q)), "4")
    if q.denominator == 2 and int(q * 2) in (3, 5, 7, 9):
        return (str(int(q * 2)), "8")
    return None


def _measure_voice1_quarters(measure: ET.Element, div: int) -> tuple[Optional[Fraction], bool]:
    notes = measure.findall("note")
    is_rest_only = (not notes) or all(n.find("rest") is not None for n in notes)
    if is_rest_only:
        return None, True
    principal_notes = [
        n
        for n in notes
        if n.find("chord") is None
        and n.find("grace") is None
        and not ((r := n.find("rest")) is not None and r.get("measure") == "yes")
    ]
    if not principal_notes:
        return None, False
    voices = [(n.findtext("voice") or "1").strip() or "1" for n in principal_notes]
    target_v = "1" if "1" in voices else voices[0]
    total = 0
    for note, v in zip(principal_notes, voices):
        if v != target_v:
            continue
        dur_txt = (note.findtext("duration") or "").strip()
        if dur_txt.isdigit():
            total += int(dur_txt)
    if total <= 0:
        return None, False
    return Fraction(total, max(1, div)), False


def _measure_all_voice_quarters(measure: ET.Element, div: int) -> list[Fraction]:
    """Return total quarter-note durations per ``(staff, voice)`` for non-chord, non-grace notes.

    Whole-measure rests (``<rest measure="yes"/>``) are excluded because their duration reflects
    the currently declared meter rather than independent rhythmic evidence.
    """
    totals: dict[tuple[str, str], int] = {}
    for note in measure.findall("note"):
        if note.find("chord") is not None or note.find("grace") is not None:
            continue
        r_el = note.find("rest")
        if r_el is not None and r_el.get("measure") == "yes":
            continue
        staff = (note.findtext("staff") or "1").strip() or "1"
        voice = (note.findtext("voice") or "1").strip() or "1"
        dur_txt = (note.findtext("duration") or "").strip()
        if dur_txt.isdigit():
            totals[(staff, voice)] = totals.get((staff, voice), 0) + int(dur_txt)
    d = max(1, div)
    return [Fraction(tot, d) for tot in totals.values() if tot > 0]


def _has_section_boundary_before(measures: Sequence[ET.Element], idx: int) -> bool:
    if idx == 0:
        return True
    cur = measures[idx]
    if has_section_heading(cur):
        return True
    if cur.find("./attributes/key") is not None or cur.find("./attributes/time") is not None:
        return True
    prev = measures[idx - 1]
    for bl in prev.findall("barline"):
        if bl.find("repeat") is not None:
            return True
        style = (bl.findtext("bar-style") or "").strip().lower()
        if style in _SECTION_BAR_STYLES:
            return True
    return False


class _PartMeterAnalysis(NamedTuple):
    divs: list[int]
    is_rest: list[bool]
    declared_ts: list[Optional[tuple[str, str]]]
    active_decl_at: list[Optional[tuple[str, str]]]
    boundary: list[bool]
    cands: list[Optional[tuple[str, str]]]
    existing_timeline: list[Optional[tuple[str, str]]]


def _analyze_part_meter(measures: Sequence[ET.Element]) -> _PartMeterAnalysis:
    divs: list[int] = []
    quarters: list[Optional[Fraction]] = []
    is_rest: list[bool] = []
    declared_ts: list[Optional[tuple[str, str]]] = []
    boundary: list[bool] = []

    cur_div = 4
    for i, m in enumerate(measures):
        for a in m.findall("attributes"):
            d_txt = (a.findtext("divisions") or "").strip()
            if d_txt.isdigit():
                cur_div = max(1, int(d_txt))
        divs.append(cur_div)
        q_val, rest_only = _measure_voice1_quarters(m, cur_div)
        quarters.append(q_val)
        is_rest.append(rest_only)

        ts_found: Optional[tuple[str, str]] = None
        for t in m.findall("./attributes/time"):
            b = (t.findtext("beats") or "").strip()
            bt = (t.findtext("beat-type") or "").strip()
            if b.isdigit() and bt.isdigit() and int(b) > 0 and int(bt) > 0:
                ts_found = (b, bt)
        declared_ts.append(ts_found)
        boundary.append(_has_section_boundary_before(measures, i))

    cands: list[Optional[tuple[str, str]]] = []
    active_decl_at: list[Optional[tuple[str, str]]] = []
    existing_timeline: list[Optional[tuple[str, str]]] = []
    active_decl: Optional[tuple[str, str]] = None
    for i, m in enumerate(measures):
        if declared_ts[i] is not None:
            active_decl = declared_ts[i]
        active_decl_at.append(active_decl)
        existing_timeline.append(active_decl)

        if is_rest[i] or quarters[i] is None:
            cands.append(None)
            continue
        pref_bt = active_decl[1] if active_decl is not None else None
        voice_qs = _measure_all_voice_quarters(m, divs[i])
        if (
            active_decl is not None
            and Fraction(int(active_decl[0]) * 4, int(active_decl[1])) in voice_qs
        ):
            cands.append(active_decl)
        else:
            cands.append(_quarter_duration_to_time_sig(quarters[i], preferred_beat_type=pref_bt))

    return _PartMeterAnalysis(
        divs=divs,
        is_rest=is_rest,
        declared_ts=declared_ts,
        active_decl_at=active_decl_at,
        boundary=boundary,
        cands=cands,
        existing_timeline=existing_timeline,
    )


def _infer_meter_timeline(
    cands: Sequence[Optional[tuple[str, str]]],
    declared_sets: Sequence[set[tuple[str, str]]],
    active_decl_sets: Sequence[set[tuple[str, str]]],
    boundary: Sequence[bool],
) -> Optional[list[tuple[str, str]]]:
    n_bars = len(cands)
    raw_runs: list[tuple[tuple[str, str], list[int]]] = []
    for i, c in enumerate(cands):
        if c is None:
            continue
        if raw_runs and raw_runs[-1][0] == c:
            raw_runs[-1][1].append(i)
        else:
            raw_runs.append((c, [i]))

    valid_runs: list[list[object]] = []
    for ts, idxs in raw_runs:
        if len(idxs) >= 2 or (
            len(idxs) == 1
            and (ts in declared_sets[idxs[0]] or ts in active_decl_sets[idxs[0]])
        ):
            if valid_runs and valid_runs[-1][0] == ts:
                valid_runs[-1][2] = idxs[-1]
            else:
                valid_runs.append([ts, idxs[0], idxs[-1]])

    if not valid_runs:
        return None

    inferred: list[tuple[str, str]] = [valid_runs[0][0]] * n_bars  # type: ignore[list-item]
    for k, (ts, start_i, end_i) in enumerate(valid_runs):
        s_i, e_i = int(start_i), int(end_i)
        for j in range(s_i, e_i + 1):
            inferred[j] = ts  # type: ignore[assignment]
        if k + 1 < len(valid_runs):
            next_ts, next_s_raw, _ = valid_runs[k + 1]
            next_s = int(next_s_raw)
            split_idx = next_s
            for g in range(e_i + 1, next_s + 1):
                if boundary[g]:
                    split_idx = g
                    break
            for j in range(e_i + 1, split_idx):
                inferred[j] = ts  # type: ignore[assignment]
            for j in range(split_idx, next_s):
                inferred[j] = next_ts  # type: ignore[assignment]
        else:
            for j in range(e_i + 1, n_bars):
                inferred[j] = ts  # type: ignore[assignment]
    return inferred


def _apply_inferred_meter_to_part(
    part: ET.Element,
    measures: Sequence[ET.Element],
    analysis: _PartMeterAnalysis,
    inferred: Sequence[tuple[str, str]],
) -> int:
    changed = 0
    divs = analysis.divs
    is_rest = analysis.is_rest
    n_bars = len(measures)

    if analysis.existing_timeline != list(inferred):
        for mi, m in enumerate(measures):
            b, bt = inferred[mi]
            need_time = (mi == 0) or (inferred[mi] != inferred[mi - 1])
            for attrs in m.findall("attributes"):
                for old_t in list(attrs.findall("time")):
                    attrs.remove(old_t)
            if need_time:
                attrs = m.find("attributes")
                if attrs is None:
                    attrs = ET.Element("attributes")
                    ins_m = 1 if len(m) > 0 and m[0].tag == "print" else 0
                    m.insert(ins_m, attrs)
                t_el = ET.Element("time")
                ET.SubElement(t_el, "beats").text = b
                ET.SubElement(t_el, "beat-type").text = bt
                _insert_attr_child_in_order(attrs, t_el)
            for attrs in list(m.findall("attributes")):
                if len(attrs) == 0:
                    m.remove(attrs)

            expected_dur = max(1, int(round(divs[mi] * int(b) * 4 / max(1, int(bt)))))
            has_measure_rest = any(
                (r := n.find("rest")) is not None and r.get("measure") == "yes"
                for n in m.findall("note")
            )
            if has_measure_rest or is_rest[mi]:
                old_cursor = 0
                new_cursor = 0
                for ch in list(m):
                    if ch.tag == "note":
                        if ch.find("grace") is not None or ch.find("chord") is not None:
                            continue
                        r_el = ch.find("rest")
                        old_dur = _note_duration(ch)
                        if r_el is not None and r_el.get("measure") == "yes":
                            dur_el = ch.find("duration")
                            if dur_el is None:
                                dur_el = ET.Element("duration")
                                ch.insert(list(ch).index(r_el) + 1, dur_el)
                            if dur_el.text != str(expected_dur):
                                dur_el.text = str(expected_dur)
                            for stale_tag in ("type", "dot"):
                                for stale in list(ch.findall(stale_tag)):
                                    ch.remove(stale)
                            old_cursor += old_dur
                            new_cursor += expected_dur
                        else:
                            old_cursor += old_dur
                            new_cursor += old_dur
                    elif ch.tag == "backup":
                        old_b_dur = _note_duration(ch)
                        target_old = max(0, old_cursor - old_b_dur)
                        new_b_dur = max(0, new_cursor - target_old)
                        if new_b_dur == 0:
                            m.remove(ch)
                        elif new_b_dur != old_b_dur:
                            b_dur = ch.find("duration")
                            if b_dur is None:
                                b_dur = ET.SubElement(ch, "duration")
                            b_dur.text = str(new_b_dur)
                        old_cursor = target_old
                        new_cursor = max(0, new_cursor - new_b_dur)
                    elif ch.tag == "forward":
                        old_f_dur = _note_duration(ch)
                        new_f_dur = old_f_dur
                        if is_rest[mi] and new_cursor + old_f_dur > expected_dur:
                            new_f_dur = max(0, expected_dur - new_cursor)
                            f_dur = ch.find("duration")
                            if new_f_dur == 0:
                                m.remove(ch)
                            elif f_dur is not None:
                                f_dur.text = str(new_f_dur)
                        old_cursor += old_f_dur
                        new_cursor += new_f_dur

        transitions = [
            f"M{mi + 1}={b}/{bt}"
            for mi, (b, bt) in enumerate(inferred)
            if mi == 0 or inferred[mi] != inferred[mi - 1]
        ]
        log.info(
            "Reconciled time signatures on %s (%d bars): %s",
            part.get("id", "P1"),
            n_bars,
            ", ".join(transitions),
        )
        changed = 1

    repaired_tup_bars = 0
    for mi, m in enumerate(measures):
        if is_rest[mi]:
            continue
        b, bt = inferred[mi]
        expected_dur = max(1, int(round(divs[mi] * int(b) * 4 / max(1, int(bt)))))
        if repair_spurious_tuplets(m, expected_dur, divs[mi], (b, bt)):
            repaired_tup_bars += 1
    if repaired_tup_bars:
        log.info(
            "Repaired spurious tuplets in %d measure(s) on %s",
            repaired_tup_bars,
            part.get("id", "P1"),
        )
    if repair_missing_triplets(part, measures, divs, inferred):
        changed = 1
    return changed


def reconcile_standard_time_signatures(root: ET.Element) -> int:
    """Infer piecewise-constant meter regimes from actual measure durations and repair wrong/missing ``<time>``.

    For multi-part scores with equal measure counts, computes a single shared meter consensus
    across parts. Ties in per-bar consensus prefer the previous bar's consensus candidate first,
    then fall back deterministically to part order (first part wins).
    """
    parts = root.findall("part")
    if not parts:
        return 0

    part_measures_list = [p.findall("measure") for p in parts]
    counts = [len(ms) for ms in part_measures_list]

    if len(parts) >= 2 and len(set(counts)) == 1 and counts[0] >= 2:
        n_bars = counts[0]
        analyses = [_analyze_part_meter(ms) for ms in part_measures_list]
        shared_cands: list[Optional[tuple[str, str]]] = []
        shared_declared_sets: list[set[tuple[str, str]]] = []
        shared_active_decl_sets: list[set[tuple[str, str]]] = []
        shared_boundary: list[bool] = []
        prev_shared_cand: Optional[tuple[str, str]] = None

        for i in range(n_bars):
            part_cands = [a.cands[i] for a in analyses if a.cands[i] is not None]
            active_decls = [a.active_decl_at[i] for a in analyses if a.active_decl_at[i] is not None]
            if not part_cands:
                shared_cands.append(None)
            else:
                confirmed_active = [c for c in part_cands if c in active_decls]
                pool = confirmed_active if confirmed_active else part_cands
                counts_map = Counter(pool)
                chosen = max(
                    counts_map.keys(),
                    key=lambda ts: (counts_map[ts], ts == prev_shared_cand),
                )
                shared_cands.append(chosen)
                prev_shared_cand = chosen

            shared_declared_sets.append(
                {a.declared_ts[i] for a in analyses if a.declared_ts[i] is not None}
            )
            shared_active_decl_sets.append(
                {a.active_decl_at[i] for a in analyses if a.active_decl_at[i] is not None}
            )
            shared_boundary.append(any(a.boundary[i] for a in analyses))

        inferred = _infer_meter_timeline(
            shared_cands, shared_declared_sets, shared_active_decl_sets, shared_boundary
        )
        if inferred is None:
            return 0

        changed_parts = 0
        for part, measures, analysis in zip(parts, part_measures_list, analyses):
            changed_parts += _apply_inferred_meter_to_part(part, measures, analysis, inferred)
        return changed_parts

    changed_parts = 0
    for part, measures in zip(parts, part_measures_list):
        if len(measures) < 2:
            continue
        analysis = _analyze_part_meter(measures)
        declared_sets = [{ts} if ts is not None else set() for ts in analysis.declared_ts]
        active_decl_sets = [{ts} if ts is not None else set() for ts in analysis.active_decl_at]
        inferred = _infer_meter_timeline(
            analysis.cands, declared_sets, active_decl_sets, analysis.boundary
        )
        if inferred is None:
            continue
        changed_parts += _apply_inferred_meter_to_part(part, measures, analysis, inferred)
    return changed_parts


def apply_score_options(
    root: ET.Element,
    options: Optional[ConversionOptions],
    *,
    preserve_break_indices: Optional[set[int]] = None,
) -> ET.Element:
    """Apply Section 3 post-processing options (transpose, clef, instrument, layout, courtesy accidentals) to ``root``."""
    if options is None:
        normalize_default_instruments(root)
        add_courtesy_accidentals(root)
        return root
    if options.transpose_semitones != 0:
        transpose_score(root, options.transpose_semitones)
    if options.clef_override != "auto":
        apply_clef_override(root, options.clef_override)
    if options.instrument_name.lower() != "auto":
        apply_instrument_override(root, options.instrument_name)
    else:
        normalize_default_instruments(root)
    if not options.keep_line_breaks:
        strip_layout_breaks(root, preserve_measure_indices=preserve_break_indices)
    add_courtesy_accidentals(root)
    return root


def _has_explicit_title(root: ET.Element) -> bool:
    for xp in ("movement-title", "work/work-title"):
        el = root.find(xp)
        if el is not None and (el.text or "").strip():
            return True
    return False


def _first_system_rehearsals(part: Optional[ET.Element]) -> set[str]:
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


def _ends_with_final_barline(part: Optional[ET.Element]) -> bool:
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


def _parse_layout_float(raw: Optional[str], *, default: float, positive: bool) -> float:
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
        _insert_child_in_order(defaults, scaling, _DEFAULTS_CHILD_ORDER_IDX)

    pl = defaults.find("page-layout")
    if pl is None:
        pl = ET.Element("page-layout")
        ET.SubElement(pl, "page-height").text = f"{_DEFAULT_PAGE_HEIGHT_TENTHS:.2f}"
        ET.SubElement(pl, "page-width").text = f"{_DEFAULT_PAGE_WIDTH_TENTHS:.2f}"
        pm_new = ET.SubElement(pl, "page-margins", type="both")
        margin_txt = f"{_DEFAULT_PAGE_MARGIN_TENTHS:.4f}"
        for tag in ("left-margin", "right-margin", "top-margin", "bottom-margin"):
            ET.SubElement(pm_new, tag).text = margin_txt
        _insert_child_in_order(defaults, pl, _DEFAULTS_CHILD_ORDER_IDX)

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
) -> Optional[str]:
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


def merge_scores(
    roots: Sequence[ET.Element],
    title: str | None = None,
    options: Optional[ConversionOptions] = None,
    *,
    fallback_title: str | None = None,
) -> ET.Element:
    """Concatenate pages/movements part-by-part into a single score-partwise tree.

    Only Page 1 (``roots[0]``) is inspected for score-level ``<work-title>`` / ``<movement-title>`` resolution via
    :func:`apply_work_title`; Page 2+ roots are not mutated (only suppressed as continuation headings when matching
    the active work/subtitle, a running part header, or a Measure-1 rehearsal mark). In ``fallback_title`` mode,
    continuation pages whose detected heading is a tempo word (e.g. ``"Andante"``) or page number (``"65"``) are
    suppressed as bold section headings while tempos remain rendered via ``tempo.py``.
    """
    if not roots:
        raise MergeError("No scores to merge")
    merged = copy.deepcopy(roots[0])
    base_parts = merged.findall("part")
    if not base_parts:
        raise MergeError("First score has no parts")

    for p in base_parts:
        for m in p.findall("measure"):
            p.remove(m)

    keep_breaks = bool(options.keep_line_breaks) if options is not None else False
    part_names_lower = {
        (sp.findtext("part-name") or "").strip().lower()
        for sp in merged.findall("./part-list/score-part")
        if (sp.findtext("part-name") or "").strip()
    }
    effective_title = apply_work_title(
        merged,
        title=title,
        fallback_title=fallback_title,
        part_names_lower=part_names_lower,
    )
    preserved_mtitle = ((merged.findtext("movement-title") or "").strip() or None) if effective_title else None
    is_explicit_override = bool((title or "").strip())
    is_fallback_mode = (not is_explicit_override) and bool((fallback_title or "").strip())
    effective_title_key = _normalize_title_key(effective_title) if effective_title else ""
    preserved_mtitle_key = _normalize_title_key(preserved_mtitle) if preserved_mtitle else ""
    active_work_title_key = effective_title_key
    active_subtitle_key = preserved_mtitle_key
    n_base = len(base_parts)
    counters = [0] * n_base
    active_divs = [1] * n_base
    active_times: list[tuple[str, str]] = [("4", "4")] * n_base
    part_staves = [1] * n_base
    for r in roots:
        for pi, r_part in enumerate(r.findall("part")[:n_base]):
            part_staves[pi] = max(part_staves[pi], _part_declared_staves(r_part))

    section_start_indices: set[int] = set()
    page_start_candidates: list[tuple[int, bool]] = []
    prev_page_ended_final = False

    for idx, root in enumerate(roots, start=1):
        title_source = merged if (idx == 1 and is_fallback_mode) else root
        mtitle = _movement_title(title_source, idx)
        has_explicit_title = _has_explicit_title(title_source)
        parts = root.findall("part")
        sys0_rehearsals = _first_system_rehearsals(parts[0] if parts else None)
        if len(parts) != n_base:
            log.warning("Section %d (%s) has %d part(s), expected %d - extra parts dropped, missing padded",
                        idx, mtitle, len(parts), n_base)
        section_parts = parts[:n_base]
        section_target = max((len(p.findall("measure")) for p in section_parts), default=0)
        prev_active_times = list(active_times)
        sec_counts = [0] * n_base

        for pi, part in enumerate(section_parts):
            measures = part.findall("measure")
            sec_counts[pi] = len(measures)
            for mi, m in enumerate(measures):
                m = copy.deepcopy(m)
                if idx > 1 and mi == 0:
                    for attrs in list(m.findall("attributes")):
                        for dup_tr in list(attrs.findall("transpose")):
                            attrs.remove(dup_tr)
                        if len(attrs) == 0:
                            m.remove(attrs)
                for a in m.findall("attributes"):
                    d_txt = (a.findtext("divisions") or "").strip()
                    if d_txt.isdigit() and int(d_txt) > 0:
                        active_divs[pi] = int(d_txt)
                    for t in a.findall("time"):
                        b_txt = (t.findtext("beats") or "").strip()
                        bt_txt = (t.findtext("beat-type") or "").strip()
                        if b_txt.isdigit() and bt_txt.isdigit() and int(b_txt) > 0 and int(bt_txt) > 0:
                            active_times[pi] = (b_txt, bt_txt)
                counters[pi] += 1
                m.set("number", str(counters[pi]))
                if pi == 0 and mi > 0 and has_section_heading(m):
                    section_start_indices.add(counters[0] - 1)
                if len(roots) > 1 and mi == 0 and pi == 0:
                    if idx == 1:
                        has_tempo_dir = (
                            m.find("./direction/direction-type/metronome") is not None
                            or m.find("./direction/sound[@tempo]") is not None
                        )
                        mtitle_key = _normalize_title_key(mtitle)
                        skip_title_overlap = bool(effective_title) and has_tempo_dir
                        is_dup_of_work_title = bool(effective_title_key) and mtitle_key == effective_title_key
                        is_dup_of_subtitle = bool(preserved_mtitle_key) and mtitle_key == preserved_mtitle_key
                        is_invalid_p1_heading = (
                            bool(effective_title)
                            and not _validate_work_title_candidate(mtitle, part_names_lower=part_names_lower)[0]
                        )
                        if not (
                            skip_title_overlap
                            or is_dup_of_work_title
                            or is_dup_of_subtitle
                            or is_invalid_p1_heading
                            or has_section_heading(m)
                        ):
                            _mark_movement_start(m, mtitle, new_page=False)
                    else:
                        wt = (root.findtext("./work/work-title") or "").strip()
                        mt = (root.findtext("movement-title") or "").strip()

                        def _is_suppressed_candidate(cand: str) -> bool:
                            if not cand:
                                return True
                            if matches_running_part_name(cand, part_names_lower):
                                return True
                            if cand in sys0_rehearsals:
                                return True
                            if is_fallback_mode and not _validate_work_title_candidate(
                                cand, part_names_lower=part_names_lower
                            )[0]:
                                return True
                            return False

                        wt_ok = bool(wt) and not _is_suppressed_candidate(wt)
                        mt_ok = bool(mt) and not _is_suppressed_candidate(mt)
                        wt_key = _normalize_title_key(wt) if wt_ok else ""
                        mt_key = _normalize_title_key(mt) if mt_ok else ""

                        heading_to_stamp: Optional[str] = None
                        known_running_keys = {
                            k for k in (active_work_title_key, active_subtitle_key, effective_title_key) if k
                        }
                        if wt_ok and wt_key not in known_running_keys:
                            # Case A: new work/piece on continuation page.
                            active_work_title_key = wt_key
                            if mt_ok and mt_key != wt_key:
                                heading_to_stamp = f"{wt} \u2014 {mt}"
                                active_subtitle_key = mt_key
                            else:
                                heading_to_stamp = wt
                                active_subtitle_key = ""
                        elif mt_ok and mt_key not in known_running_keys:
                            # Case B: new distinct movement/subtitle under the active work.
                            heading_to_stamp = mt
                            active_subtitle_key = mt_key
                        elif not is_fallback_mode and not wt and not mt:
                            heading_to_stamp = f"Page {idx}"

                        if heading_to_stamp is None or has_section_heading(m):
                            if heading_to_stamp is None and (wt or mt):
                                log.debug(
                                    "Suppressed continuation heading on page %d "
                                    "(wt=%r, mt=%r, active_wt=%r, active_mt=%r)",
                                    idx,
                                    wt,
                                    mt,
                                    active_work_title_key,
                                    active_subtitle_key,
                                )
                            if keep_breaks:
                                m.insert(0, ET.Element("print", {"new-page": "yes"}))
                        else:
                            _mark_movement_start(m, heading_to_stamp, new_page=keep_breaks)
                            # Track page-start candidates from lead part (pi == 0) only.
                            if has_explicit_title:
                                page_start_candidates.append((counters[0] - 1, prev_page_ended_final))
                base_parts[pi].append(m)

        if section_target > 0:
            ref_pi = max(
                range(len(section_parts)),
                key=lambda i: len(section_parts[i].findall("measure")),
            )
            section_ts_timeline: list[tuple[str, str]] = []
            ref_ts = prev_active_times[ref_pi]
            for rm in section_parts[ref_pi].findall("measure"):
                for t in rm.findall("./attributes/time"):
                    b_txt = (t.findtext("beats") or "").strip()
                    bt_txt = (t.findtext("beat-type") or "").strip()
                    if b_txt.isdigit() and bt_txt.isdigit() and int(b_txt) > 0 and int(bt_txt) > 0:
                        ref_ts = (b_txt, bt_txt)
                section_ts_timeline.append(ref_ts)

            for pi in range(n_base):
                if sec_counts[pi] >= section_target:
                    continue
                missing_bars = section_target - sec_counts[pi]
                for sec_mi in range(sec_counts[pi], section_target):
                    target_ts = section_ts_timeline[sec_mi]
                    counters[pi] += 1
                    emit_ts = target_ts if (counters[pi] == 1 or target_ts != active_times[pi]) else None
                    emit_div = active_divs[pi] if counters[pi] == 1 else None
                    b_str, bt_str = target_ts
                    expected_dur = max(
                        1, int(round(active_divs[pi] * int(b_str) * 4 / max(1, int(bt_str))))
                    )
                    base_parts[pi].append(
                        _make_whole_rest_measure(
                            str(counters[pi]),
                            expected_dur,
                            staves=part_staves[pi],
                            divisions=emit_div,
                            time_sig=emit_ts,
                        )
                    )
                    active_times[pi] = target_ts
                log.warning(
                    "Section %d (%s): part %s had %d/%d measure(s) — padded %d whole-rest measure(s)",
                    idx,
                    mtitle,
                    base_parts[pi].get("id", f"P{pi + 1}"),
                    sec_counts[pi],
                    section_target,
                    missing_bars,
                )

        prev_page_ended_final = _ends_with_final_barline(parts[0] if parts else None)
        log.info("Merged section %d: %s (%d measures)", idx, mtitle, section_target)

    has_midpage_sections = bool(section_start_indices)
    for m_idx, prev_final in page_start_candidates:
        if has_midpage_sections or prev_final:
            section_start_indices.add(m_idx)

    reconcile_part_measure_counts(merged)
    ensure_complete_measures(merged)
    reconcile_standard_time_signatures(merged)
    apply_score_options(merged, options, preserve_break_indices=section_start_indices)
    if options is None:
        strip_layout_breaks(merged, preserve_measure_indices=section_start_indices)
    if effective_title is not None:
        finalize_header_credits(merged)
    return merged


def write_musicxml(root: ET.Element, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)
    log.info("Wrote MusicXML %s", path)
    return path


def merge_files(
    files: Sequence[Path],
    out: Path,
    title: str | None = None,
    options: Optional[ConversionOptions] = None,
    *,
    sort_files: bool = True,
    fallback_title: str | None = None,
) -> Path:
    file_list = sorted(Path(f) for f in files) if sort_files else [Path(f) for f in files]
    log.info("Merging %d file(s) into %s (sort_files=%s)", len(file_list), out, sort_files)
    return write_musicxml(
        merge_scores([read_score(f) for f in file_list], title, options=options, fallback_title=fallback_title),
        out,
    )
