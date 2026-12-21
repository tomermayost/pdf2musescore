"""MusicXML tuplet sanitization, spurious-tuplet removal, and missing-triplet repair."""

from __future__ import annotations

import copy
import logging
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

from .xml_utils import (
    TYPE_TO_QUARTERS,
    _insert_attr_child_in_order,
    _note_duration,
    duration_to_type_and_dots,
)

log = logging.getLogger(__name__)

_NOTE_TAGS_AFTER_TIME_MOD = frozenset({"stem", "notehead", "notehead-text", "staff", "beam", "notations", "lyric", "play"})
_MAX_PRE_SCALE_FACTOR = 64
_MAX_PRE_SCALE_DIVISIONS = 3840
_UNBEAMED_NOTE_TYPES = frozenset({"breve", "whole", "half", "quarter"})
_MAX_BEAM_BY_TYPE: dict[str, int] = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4}
_Event = list[ET.Element]
"""A main note followed by its ``<chord/>`` notes; they share one onset and one duration."""


@dataclass
class _ActiveRun:
    ratio: tuple[int, int]
    events: list[_Event]
    last_end: int
    divisions: int | None


class _Plan(NamedTuple):
    """Best partition of a run suffix: orphan count, beat-distance cost, group count, next index."""

    orphans: int
    cost: float
    groups: int
    next_index: int | None  # None: the first event of the suffix is an orphan

    def key(self) -> tuple[int, float, int]:
        return self.orphans, self.cost, self.groups


def _tm_ratio(note: ET.Element) -> tuple[int, int] | None:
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
    for nt in list(note.findall("notations")):
        for tup in list(nt.findall("tuplet")):
            nt.remove(tup)
        if len(nt) == 0:
            note.remove(nt)


def _measure_end_divisions(measure: ET.Element, divisions: int | None) -> int | None:
    """Return the effective ``<divisions>`` after walking ``measure``."""
    cur_div = divisions
    for attrs in measure.findall("attributes"):
        d_txt = (attrs.findtext("divisions") or "").strip()
        if d_txt.isdigit() and int(d_txt) > 0:
            cur_div = int(d_txt)
    return cur_div


def _iter_measure_tuplet_runs(
    measure: ET.Element, divisions: int | None
) -> Iterator[tuple[list[_Event], tuple[int, int], int | None]]:
    """Read-only walk yielding ``(events, ratio, run_div)`` for every contiguous tuplet run.

    Active runs are keyed by normalized ``<voice>`` (never ``(voice, staff)``) so cross-staff
    beamed tuplets stay intact. A plain note in the same voice, a ratio change, or a cursor
    discontinuity (``last_end != onset``) closes the active run. Zero XML mutation occurs.
    """
    cur_div = divisions
    cur = 0
    last_event: _Event | None = None
    runs: dict[str, _ActiveRun] = {}

    for el in measure:
        if el.tag == "attributes":
            d_txt = (el.findtext("divisions") or "").strip()
            if d_txt.isdigit() and int(d_txt) > 0:
                cur_div = int(d_txt)
            continue
        if el.tag == "backup":
            cur = max(0, cur - _note_duration(el))
            last_event = None
            continue
        if el.tag == "forward":
            cur += _note_duration(el)
            last_event = None
            continue
        if el.tag != "note":
            continue
        if el.find("grace") is not None:
            continue
        if el.find("chord") is not None and last_event is not None:
            last_event.append(el)
            continue

        onset = cur
        dur = _note_duration(el)
        cur += dur
        last_event = [el]
        voice = (el.findtext("voice") or "1").strip() or "1"
        ratio = _tm_ratio(el)
        if ratio is None:
            done = runs.pop(voice, None)
            if done is not None:
                yield done.events, done.ratio, done.divisions
            continue
        active = runs.get(voice)
        if active is not None and (active.ratio != ratio or active.last_end != onset):
            runs.pop(voice)
            yield active.events, active.ratio, active.divisions
            active = None
        if active is None:
            runs[voice] = _ActiveRun(ratio, [last_event], onset + dur, cur_div)
        else:
            active.events.append(last_event)
            active.last_end = onset + dur
            active.divisions = cur_div

    for active in runs.values():
        yield active.events, active.ratio, active.divisions


def _sync_measure_backups_for_duration_changes(
    measure: ET.Element, old_note_durs: dict[int, int]
) -> None:
    """Keep ``<backup>``/voice cursors synchronized after orphan tuplet duration changes."""
    m_num = measure.get("number", "?")
    old_cursor = 0
    new_cursor = 0
    snap_map: dict[int, int] = {0: 0}
    last_voice: str | None = None
    last_voice_staff = "1"
    last_voice_end_el: ET.Element | None = None

    for el in list(measure):
        if el.tag == "note":
            is_chord = el.find("chord") is not None
            is_grace = el.find("grace") is not None
            v = (el.findtext("voice") or "1").strip() or "1"
            s = (el.findtext("staff") or "1").strip() or "1"
            if (
                not is_chord
                and last_voice is not None
                and v != last_voice
                and new_cursor != old_cursor
            ):
                delta = new_cursor - old_cursor
                ins_idx = list(measure).index(last_voice_end_el) + 1 if last_voice_end_el is not None else 0
                if delta > 0:
                    comp = ET.Element("backup")
                    ET.SubElement(comp, "duration").text = str(delta)
                else:
                    comp = ET.Element("forward")
                    ET.SubElement(comp, "duration").text = str(-delta)
                    ET.SubElement(comp, "voice").text = last_voice
                    ET.SubElement(comp, "staff").text = last_voice_staff
                measure.insert(ins_idx, comp)
                log.debug(
                    "Measure %s: inserted compensating <%s> %d after voice %s (before voice %s)",
                    m_num,
                    comp.tag,
                    abs(delta),
                    last_voice,
                    v,
                )
                new_cursor = old_cursor
                snap_map[old_cursor] = new_cursor
            if is_grace:
                last_voice = v
                last_voice_staff = s
                last_voice_end_el = el
                continue
            if is_chord:
                if last_voice is not None:
                    last_voice_end_el = el
                continue
            old_d = old_note_durs.get(id(el), _note_duration(el))
            new_d = _note_duration(el)
            old_cursor += old_d
            new_cursor += new_d
            snap_map[old_cursor] = new_cursor
            last_voice = v
            last_voice_staff = s
            last_voice_end_el = el
        elif el.tag == "forward":
            fwd_d = _note_duration(el)
            old_cursor += fwd_d
            new_cursor += fwd_d
            snap_map[old_cursor] = new_cursor
            last_voice = None
            last_voice_end_el = None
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
            last_voice = None
            last_voice_end_el = None


def _sanitize_measure_tuplets(
    measure: ET.Element,
    divisions: int | None,
    precomputed_plans: dict[int, list[_Plan]] | None = None,
) -> int | None:
    """Rebuild tuplet start/stop marks for one measure; return the divisions in effect afterwards.

    Chord notes join their main note as one event. Contiguous runs of tuplet events are tracked
    per normalized ``<voice>`` and ratio across staves; a plain note, a ratio change, or a
    cursor discontinuity ends a run. Grace notes never take part in a tuplet.
    """
    m_num = measure.get("number", "?")
    old_note_durs = {
        id(el): _note_duration(el)
        for el in measure
        if el.tag == "note" and el.find("grace") is None and el.find("chord") is None
    }
    # Collect all runs BEFORE mutating any durations so in-place edits cannot shift later onsets.
    closed_runs = list(_iter_measure_tuplet_runs(measure, divisions))

    last_primary: ET.Element | None = None
    for el in measure:
        if el.tag in ("backup", "forward"):
            last_primary = None
            continue
        if el.tag != "note":
            continue
        _strip_tuplet_marks(el)
        if el.find("grace") is not None:
            if el.find("time-modification") is not None:
                _strip_time_mod(el)
                log.debug("Measure %s: removed time-modification from grace note", m_num)
            continue
        if el.find("chord") is not None and last_primary is not None:
            if _tm_ratio(last_primary) is None and el.find("time-modification") is not None:
                _strip_time_mod(el)
                log.debug("Measure %s: removed stray time-modification from chord note", m_num)
            continue
        last_primary = el
        if _tm_ratio(el) is None and el.find("time-modification") is not None:
            _strip_time_mod(el)
            log.debug("Measure %s: removed invalid time-modification", m_num)

    for events, ratio, rdiv in closed_runs:
        plan = precomputed_plans.get(id(events[0][0])) if precomputed_plans is not None else None
        if plan is None or not _is_valid_tuplet_plan(plan, len(events)):
            if plan is not None:
                log.debug("Measure %s: precomputed tuplet plan mismatch; recomputing", m_num)
            plan = _plan_tuplet_run(events, ratio, rdiv)
        _apply_tuplet_plan(events, ratio, rdiv, plan, m_num)

    if any(
        _note_duration(el) != old_d
        for el in measure
        if (old_d := old_note_durs.get(id(el))) is not None
    ):
        _sync_measure_backups_for_duration_changes(measure, old_note_durs)
    return _measure_end_divisions(measure, divisions)


def sanitize_part_tuplets(part: ET.Element) -> None:
    """Sanitize tuplets across ``part``, pre-scaling divisions losslessly when orphan untupling requires it."""
    measures = part.findall("measure")
    if not measures and part.tag != "part":
        measures = part.findall(".//measure")
    if not measures:
        return

    cur_div: int | None = None
    max_div = 0
    need_factor = 1
    precomputed_plans: dict[int, list[_Plan]] = {}

    for measure in measures:
        for attrs in measure.findall("attributes"):
            d_txt = (attrs.findtext("divisions") or "").strip()
            if d_txt.isdigit() and int(d_txt) > 0:
                max_div = max(max_div, int(d_txt))
        for events, ratio, rdiv in _iter_measure_tuplet_runs(measure, cur_div):
            plan = _plan_tuplet_run(events, ratio, rdiv)
            precomputed_plans[id(events[0][0])] = plan
            if rdiv is None:
                log.debug(
                    "Measure %s: unknown divisions for %d:%d run; skipping pre-scale",
                    measure.get("number", "?"),
                    *ratio,
                )
                continue
            max_div = max(max_div, rdiv)
            actual, normal = ratio
            idx = 0
            n = len(events)
            while idx < n:
                nxt = plan[idx].next_index
                if nxt is None:
                    cur_dur = _note_duration(events[idx][0])
                    if cur_dur > 0:
                        need_factor = math.lcm(need_factor, Fraction(cur_dur * actual, normal).denominator)
                    idx += 1
                else:
                    idx = nxt
        cur_div = _measure_end_divisions(measure, cur_div)

    if need_factor > 1:
        if need_factor <= _MAX_PRE_SCALE_FACTOR and max_div > 0 and max_div * need_factor <= _MAX_PRE_SCALE_DIVISIONS:
            _scale_part_divisions(part, need_factor, [])
        else:
            log.warning(
                "Part %s: orphan tuplet pre-scale factor x%d (max_div=%d) exceeds cap (%d / %d); proceeding without scaling",
                part.get("id", "P1"),
                need_factor,
                max_div,
                _MAX_PRE_SCALE_FACTOR,
                _MAX_PRE_SCALE_DIVISIONS,
            )

    cur_div = None
    for measure in measures:
        cur_div = _sanitize_measure_tuplets(measure, cur_div, precomputed_plans=precomputed_plans)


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


def _strip_beams_for_type(note: ET.Element, new_type: str, m_num: str) -> None:
    """Drop ``<beam>`` elements incompatible with ``new_type`` after visual resync."""
    if new_type in _UNBEAMED_NOTE_TYPES:
        for beam_el in list(note.findall("beam")):
            note.remove(beam_el)
            log.debug("Measure %s: stripped <beam> from untupled %s note", m_num, new_type)
        return
    max_level = _MAX_BEAM_BY_TYPE.get(new_type)
    if max_level is None:
        return
    for beam_el in list(note.findall("beam")):
        num_txt = (beam_el.get("number") or "1").strip()
        if num_txt.isdigit() and int(num_txt) > max_level:
            note.remove(beam_el)
            log.debug(
                "Measure %s: stripped <beam number=%s> from untupled %s note",
                m_num,
                num_txt,
                new_type,
            )


def _untuplet(
    event: _Event,
    ratio: tuple[int, int],
    divisions: int | None = None,
    m_num: str = "?",
) -> None:
    """Drop tuplet timing from an orphan event, restoring plain durations and matching visual type."""
    actual, normal = ratio
    for note in event:
        _strip_time_mod(note)
        dur_el = note.find("duration")
        cur_dur = _note_duration(note)
        if dur_el is None or cur_dur <= 0 or (cur_dur * actual) % normal != 0:
            continue
        new_dur = (cur_dur * actual) // normal
        dur_el.text = str(new_dur)
        if not divisions or divisions <= 0:
            continue
        rest_el = note.find("rest")
        if rest_el is not None and rest_el.get("measure") == "yes":
            continue
        type_el = note.find("type")
        if type_el is None or _plain_visual_ticks(note, divisions) == new_dur:
            continue
        td = duration_to_type_and_dots(new_dur, divisions)
        if td is None:
            log.debug(
                "Measure %s: untupled duration %d at div=%d is not a standard type/dots value; keeping <type>%s</type>",
                m_num,
                new_dur,
                divisions,
                (type_el.text or "").strip(),
            )
            continue
        new_type, new_dots = td
        type_el.text = new_type
        for old_dot in list(note.findall("dot")):
            note.remove(old_dot)
        if new_dots > 0:
            dot_idx = list(note).index(type_el) + 1
            for offset in range(new_dots):
                note.insert(dot_idx + offset, ET.Element("dot"))
        _strip_beams_for_type(note, new_type, m_num)


def _unit_candidates(
    events: Sequence[_Event], ratio: tuple[int, int], divisions: int | None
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


def _group_cost(span: Fraction, divisions: int | None) -> float:
    """Distance (in octaves of length) from one quarter-note beat; 0 when divisions are unknown."""
    if not divisions or span <= 0:
        return 0.0
    return abs(math.log2(span / divisions))


def _plan_tuplet_run(
    run: Sequence[_Event], ratio: tuple[int, int], divisions: int | None
) -> list[_Plan]:
    """Return DP partition table for ``run`` without mutating XML."""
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
    return best


def _is_valid_tuplet_plan(plan: Sequence[_Plan], n: int) -> bool:
    """Verify ``plan`` has length ``n + 1`` and all ``next_index`` entries stay in bounds."""
    if len(plan) != n + 1:
        return False
    for i in range(n):
        nxt = plan[i].next_index
        if nxt is not None and not (i < nxt <= n):
            return False
    return True


def _apply_tuplet_plan(
    run: Sequence[_Event],
    ratio: tuple[int, int],
    divisions: int | None,
    plan: Sequence[_Plan],
    m_num: str = "?",
) -> None:
    """Apply a DP partition plan to ``run`` (un-tupling orphans and marking complete groups)."""
    n = len(run)
    i = 0
    while i < n:
        nxt = plan[i].next_index
        if nxt is None:
            log.debug("Measure %s: removed orphan %d:%d tuplet timing from 1 event", m_num, *ratio)
            _untuplet(run[i], ratio, divisions, m_num)
            i += 1
            continue
        group = list(run[i:nxt])
        for ev in group:
            _sync_chord_time_mod(ev)
        _mark_tuplet(group)
        i = nxt


def _close_tuplet_run(
    run: list[_Event], ratio: tuple[int, int], divisions: int | None, m_num: str = "?"
) -> None:
    """Split a run of same-ratio tuplet events into complete groups and mark them."""
    _apply_tuplet_plan(run, ratio, divisions, _plan_tuplet_run(run, ratio, divisions), m_num)


def _plain_visual_ticks(note: ET.Element, div: int) -> int | None:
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


def _voice_forward_durations(measure: ET.Element) -> dict[str, int]:
    """Sum ``<forward>`` durations attributed to each voice within ``measure``."""
    totals: dict[str, int] = {}
    children = list(measure)
    active_voice: str | None = None
    for idx, ch in enumerate(children):
        if ch.tag == "backup":
            active_voice = None
        elif ch.tag == "note":
            if ch.find("grace") is not None:
                continue
            active_voice = (ch.findtext("voice") or "1").strip() or "1"
        elif ch.tag == "forward":
            fwd_d = _note_duration(ch)
            if fwd_d <= 0:
                continue
            voice = (ch.findtext("voice") or "").strip()
            if not voice:
                if active_voice is not None:
                    voice = active_voice
                else:
                    for nxt in children[idx + 1 :]:
                        if nxt.tag == "backup":
                            break
                        if nxt.tag == "note" and nxt.find("grace") is None:
                            voice = (nxt.findtext("voice") or "1").strip() or "1"
                            break
            if voice:
                totals[voice] = totals.get(voice, 0) + fwd_d
    return totals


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
    last_voice: str | None = None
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
    fwd_by_voice = _voice_forward_durations(measure)

    changed = False
    old_span_by_voice: dict[str, int] = {}
    delta_by_voice: dict[str, int] = {}
    m_num = measure.get("number", "?")

    for voice, groups in voice_groups.items():
        fwd_dur = fwd_by_voice.get(voice, 0)
        cur_span = fwd_dur
        untupled_span = fwd_dur
        candidates: list[tuple[list[ET.Element], int]] = []

        for grp in groups:
            prim = grp[0]
            dur_txt = (prim.findtext("duration") or "").strip()
            cur_dur = int(dur_txt) if dur_txt.isdigit() else 0
            cur_span += cur_dur

            tm = prim.find("time-modification")
            new_dur: int | None = None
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
    """Multiply all ``<divisions>``, ``<duration>``, and signed ``<offset>`` values in ``part`` by ``factor``."""
    if factor <= 1:
        return
    part_measures = part.findall("measure")
    if not part_measures:
        return

    m0_has_leading_div = False
    m0_lead_attrs: ET.Element | None = None
    m0_ins_idx = 0
    for idx, ch in enumerate(part_measures[0]):
        if ch.tag in ("note", "backup", "forward"):
            break
        if ch.tag == "print":
            m0_ins_idx = idx + 1
            continue
        if ch.tag == "attributes":
            if m0_lead_attrs is None:
                m0_lead_attrs = ch
            d_txt = (ch.findtext("divisions") or "").strip()
            if d_txt.isdigit() and int(d_txt) > 0:
                m0_has_leading_div = True

    for m in part_measures:
        for attrs in m.findall("attributes"):
            d_el = attrs.find("divisions")
            if d_el is not None and (d_el.text or "").strip().isdigit() and int(d_el.text.strip()) > 0:
                d_el.text = str(int(d_el.text.strip()) * factor)
        for tag in ("note", "backup", "forward", "figured-bass"):
            for el in m.findall(tag):
                dur_el = el.find("duration")
                if dur_el is not None and (dur_el.text or "").strip().isdigit():
                    dur_el.text = str(int(dur_el.text.strip()) * factor)
        for tag in ("direction", "harmony"):
            for el in m.findall(tag):
                off_el = el.find("offset")
                if off_el is None:
                    continue
                off_txt = (off_el.text or "").strip()
                try:
                    off_val = int(off_txt)
                except ValueError:
                    continue
                off_el.text = str(off_val * factor)

    if not m0_has_leading_div:
        if m0_lead_attrs is None:
            m0_lead_attrs = ET.Element("attributes")
            part_measures[0].insert(m0_ins_idx, m0_lead_attrs)
        base_div = divs[0] if divs else 1
        d_el = ET.Element("divisions")
        d_el.text = str(base_div * factor)
        _insert_attr_child_in_order(m0_lead_attrs, d_el)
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


def _measure_primary_note_onsets(measure: ET.Element) -> dict[int, int]:
    """Return ``{id(primary_note): onset_ticks}`` across ``measure`` in document order."""
    cur = 0
    onsets: dict[int, int] = {}
    for el in measure:
        if el.tag == "backup":
            cur = max(0, cur - _note_duration(el))
        elif el.tag == "forward":
            cur += _note_duration(el)
        elif el.tag == "note":
            if el.find("grace") is not None or el.find("chord") is not None:
                continue
            onsets[id(el)] = cur
            cur += _note_duration(el)
    return onsets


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
        note_onsets = _measure_primary_note_onsets(measure)
        voice_groups = _group_voice_notes(measure)
        fwd_by_voice = _voice_forward_durations(measure)
        old_span_by_voice: dict[str, int] = {}
        delta_by_voice: dict[str, int] = {}
        m_num = measure.get("number", str(mi + 1))
        m_repaired = False

        for voice, groups in voice_groups.items():
            if len(groups) < 3:
                continue
            cur_span = fwd_by_voice.get(voice, 0)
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
                o0 = note_onsets.get(id(win[0][0]))
                o1 = note_onsets.get(id(win[1][0]))
                o2 = note_onsets.get(id(win[2][0]))
                if (
                    o0 is None
                    or o1 is None
                    or o2 is None
                    or o0 + _note_duration(win[0][0]) != o1
                    or o1 + _note_duration(win[1][0]) != o2
                ):
                    continue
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
