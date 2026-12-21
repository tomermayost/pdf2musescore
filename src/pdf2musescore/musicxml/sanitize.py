"""MusicXML score sanitization passes (dynamics, slurs, grace notes, volta stops, and measure completeness)."""

from __future__ import annotations

import copy
import logging
import math
import xml.etree.ElementTree as ET

from .tuplets import _sanitize_measure_tuplets
from .xml_utils import _insert_attr_child_in_order, _insert_barline_child_in_order, _note_duration

log = logging.getLogger(__name__)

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
                            [i for i, ch in enumerate(nt) if ch.tag == "slur"], sls, strict=False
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
    voice_id: str | None = None,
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
        elif el.tag == "forward" or (el.tag == "note" and el.find("grace") is None and el.find("chord") is None):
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
    divisions: int | None = None,
    time_sig: tuple[str, str] | None = None,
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
        first_collapsed_idx: int | None = None
        collapsed = 0
        for m in measures[1:]:
            children = list(m)
            if not children or any(ch.tag != "barline" for ch in children):
                prev_m = m
                kept_count += 1
                continue

            stop_ending_el: ET.Element | None = None
            stop_bl_style: ET.Element | None = None
            any_bl_style: ET.Element | None = None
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
            prev_right_bl: ET.Element | None = None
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
        found_clef: ET.Element | None = None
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

    for p, ms in zip(parts, part_measures, strict=False):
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


def sanitize_non_dyadic_forwards(root: ET.Element) -> ET.Element:
    """Snap non-dyadic ``<forward>`` durations to the 1/128-whole-note grid and sync ``<backup>``."""
    snapped_count = 0
    removed_count = 0
    parts = root.findall("part") or [root]

    for part in parts:
        part_id = part.get("id", "?")
        divisions = 1
        measures = part.findall("measure")
        if not measures and part is root:
            measures = root.findall(".//measure")

        for measure in measures:
            for attrs in measure.findall("attributes"):
                d_txt = (attrs.findtext("divisions") or "").strip()
                if d_txt.isdigit() and int(d_txt) > 0:
                    divisions = int(d_txt)

            step = divisions // math.gcd(divisions, 32)
            if step <= 1:
                continue

            forwards = measure.findall("forward")
            if not any(_note_duration(fwd) % step != 0 for fwd in forwards):
                continue

            old_cursor = 0
            new_cursor = 0
            snap_map: dict[int, int] = {0: 0}
            m_snapped = 0
            m_removed = 0
            m_num = measure.get("number", "?")

            for el in list(measure):
                if el.tag == "note":
                    if el.find("grace") is not None or el.find("chord") is not None:
                        continue
                    d = _note_duration(el)
                    old_cursor += d
                    new_cursor += d
                    snap_map[old_cursor] = new_cursor
                elif el.tag == "forward":
                    old_d = _note_duration(el)
                    if old_d % step != 0:
                        snapped = int(round(old_d / step)) * step
                        if snapped <= 0:
                            measure.remove(el)
                            old_cursor += old_d
                            snap_map[old_cursor] = new_cursor
                            m_removed += 1
                            continue
                        dur_el = el.find("duration")
                        if dur_el is not None:
                            dur_el.text = str(snapped)
                        old_cursor += old_d
                        new_cursor += snapped
                        snap_map[old_cursor] = new_cursor
                        m_snapped += 1
                    else:
                        old_cursor += old_d
                        new_cursor += old_d
                        snap_map[old_cursor] = new_cursor
                elif el.tag == "backup":
                    old_b = _note_duration(el)
                    target_old = max(0, old_cursor - old_b)
                    target_new = snap_map.get(target_old, max(0, new_cursor - old_b))
                    new_b = max(0, new_cursor - target_new)
                    if new_b == 0 and old_b > 0:
                        measure.remove(el)
                    else:
                        dur_el = el.find("duration")
                        if dur_el is not None and new_b != old_b:
                            dur_el.text = str(new_b)
                    old_cursor = target_old
                    new_cursor = target_new

            snapped_count += m_snapped
            removed_count += m_removed
            if m_snapped or m_removed:
                log.debug(
                    "Part %s measure %s (div=%d, step=%d): snapped %d and removed %d non-dyadic <forward> element(s)",
                    part_id,
                    m_num,
                    divisions,
                    step,
                    m_snapped,
                    m_removed,
                )

    if snapped_count or removed_count:
        log.info(
            "Sanitized non-dyadic <forward> durations: snapped %d, removed %d",
            snapped_count,
            removed_count,
        )
    return root


def sanitize_score(root: ET.Element) -> ET.Element:
    """Fix unclosed tuplets, invalid tremolos, ghost volta bars, incomplete bars, and unpaired slurs for MuseScore 4."""
    for orn in root.findall(".//ornaments"):
        for trem in list(orn.findall("tremolo")):
            orn.remove(trem)

    parts = root.findall("part") or [root]
    for part in parts:
        divisions: int | None = None
        for measure in part.iter("measure"):
            divisions = _sanitize_measure_tuplets(measure, divisions)
    sanitize_non_dyadic_forwards(root)
    sanitize_dynamics(root)
    sanitize_orphan_grace_notes(root)
    collapse_empty_volta_stop_measures(root)
    reconcile_part_measure_counts(root)
    ensure_complete_measures(root)
    return sanitize_slurs(root)
