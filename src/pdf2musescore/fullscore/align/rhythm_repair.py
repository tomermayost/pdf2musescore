"""Measure duration, time-signature, beam, and canonical voice repair helpers."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from fractions import Fraction

from ...musicxml import TYPE_TO_QUARTERS as _TYPE_TO_QUARTERS

log = logging.getLogger(__name__)


def _is_rest_only_measure(measure: ET.Element) -> bool:
    notes = measure.findall("note")
    if not notes:
        return True
    return all(n.find("rest") is not None for n in notes)


def _extract_last_time(measure: ET.Element) -> tuple[str, str] | None:
    last_ts: tuple[str, str] | None = None
    for attrs in measure.findall("attributes"):
        for t in attrs.findall("time"):
            b = (t.findtext("beats") or "").strip()
            bt = (t.findtext("beat-type") or "").strip()
            if b and bt:
                last_ts = (b, bt)
    return last_ts


def _remove_all_time_elements(measure: ET.Element) -> None:
    for attrs in list(measure.findall("attributes")):
        for t in list(attrs.findall("time")):
            attrs.remove(t)
        if len(attrs) == 0:
            measure.remove(attrs)


def _set_single_time(measure: ET.Element, beats: str, beat_type: str) -> None:
    _remove_all_time_elements(measure)
    attrs = measure.find("attributes")
    if attrs is None:
        attrs = ET.Element("attributes")
        measure.insert(0, attrs)
    t_el = ET.SubElement(attrs, "time")
    ET.SubElement(t_el, "beats").text = str(beats)
    ET.SubElement(t_el, "beat-type").text = str(beat_type)


def _replace_measure_notes_with_rest(measure: ET.Element, expected_dur: int) -> None:
    for child in list(measure):
        if child.tag in ("note", "backup", "forward") or (
            child.tag == "direction" and child.find(".//octave-shift") is None
        ):
            measure.remove(child)
    note = ET.Element("note")
    ET.SubElement(note, "rest", measure="yes")
    ET.SubElement(note, "duration").text = str(max(1, expected_dur))
    ET.SubElement(note, "voice").text = "1"
    ET.SubElement(note, "staff").text = "1"
    bar = next(
        (ch for ch in measure if ch.tag == "barline" and (ch.get("location") or "right").strip().lower() != "left"),
        None,
    )
    if bar is not None:
        idx = list(measure).index(bar)
        measure.insert(idx, note)
    else:
        measure.append(note)


def _time_sig_quarters(ts: tuple[str, str]) -> Fraction | None:
    try:
        b = int(ts[0])
        bt = int(ts[1])
    except (TypeError, ValueError):
        return None
    if b <= 0 or bt <= 0:
        return None
    return Fraction(b * 4, bt)


def _fraction_to_time_sig(q: Fraction) -> tuple[str, str] | None:
    if q.denominator == 1 and 2 <= q.numerator <= 7:
        return (str(q.numerator), "4")
    if q.denominator == 2 and q.numerator in (3, 5, 7, 9, 11):
        return (str(q.numerator), "8")
    return None


_STEP_DOWN_TYPE: dict[str, str] = {
    "breve": "whole",
    "whole": "half",
    "half": "quarter",
    "quarter": "eighth",
    "eighth": "16th",
    "16th": "32nd",
    "32nd": "64th",
}


def _duration_to_type_and_dots(dur: int, div: int) -> tuple[str, int] | None:
    """Map an integer MusicXML duration at ``div`` divisions/quarter to ``(type, dots)`` if standard."""
    if dur <= 0:
        return None
    q = Fraction(dur, max(1, div))
    for note_type, base_q in _TYPE_TO_QUARTERS.items():
        if q == base_q:
            return (note_type, 0)
        if q == base_q * Fraction(3, 2):
            return (note_type, 1)
        if q == base_q * Fraction(7, 4):
            return (note_type, 2)
    return None


def _largest_standard_type_and_dots(max_dur: int, div: int) -> tuple[int, str, int] | None:
    """Return ``(ticks, type, dots)`` for the largest standard notation value with ``0 < ticks <= max_dur``."""
    if max_dur <= 0:
        return None
    d_unit = max(1, div)
    best: tuple[int, int, str, int] | None = None  # (ticks, -dots, type, dots)
    for note_type, base_q in _TYPE_TO_QUARTERS.items():
        for dots, mult in ((0, Fraction(1)), (1, Fraction(3, 2)), (2, Fraction(7, 4))):
            ticks_frac = base_q * mult * d_unit
            if ticks_frac.denominator != 1:
                continue
            ticks = int(ticks_frac)
            if 0 < ticks <= max_dur:
                cand = (ticks, -dots, note_type, dots)
                if best is None or cand[:2] > best[:2]:
                    best = cand
    if best is None:
        return None
    return best[0], best[2], best[3]


def _reconcile_duration_type_mismatches(measure: ET.Element, div: int) -> bool:
    """Sync ``<duration>`` when it disagrees with explicit ``<type>``/``<dot>``/``<time-modification>``."""
    d_unit = max(1, div)
    changed = False
    for note in measure.findall("note"):
        if note.find("grace") is not None:
            continue
        note_type = (note.findtext("type") or "").strip()
        base_q = _TYPE_TO_QUARTERS.get(note_type)
        if base_q is None:
            continue
        dots = len(note.findall("dot"))
        if dots == 0:
            dot_mult = Fraction(1)
        elif dots == 1:
            dot_mult = Fraction(3, 2)
        elif dots == 2:
            dot_mult = Fraction(7, 4)
        else:
            continue
        tm_mult = Fraction(1)
        tm = note.find("time-modification")
        if tm is not None:
            an_txt = (tm.findtext("actual-notes") or "").strip()
            nn_txt = (tm.findtext("normal-notes") or "").strip()
            if not (an_txt.isdigit() and nn_txt.isdigit()):
                continue
            actual, normal = int(an_txt), int(nn_txt)
            if actual <= 0 or normal <= 0:
                continue
            tm_mult = Fraction(normal, actual)
        vis_frac = base_q * dot_mult * tm_mult * d_unit
        if vis_frac.denominator != 1 or vis_frac <= 0:
            continue
        vis_ticks = int(vis_frac)
        dur_el = note.find("duration")
        if dur_el is not None and (dur_el.text or "").strip().isdigit() and int(dur_el.text.strip()) != vis_ticks:
            dur_el.text = str(vis_ticks)
            changed = True
    return changed


def _set_note_duration_and_type(
    note: ET.Element,
    new_dur: int,
    new_type: str | None = None,
    new_dots: int | None = None,
    *,
    clear_tuplet: bool = False,
) -> None:
    dur_el = note.find("duration")
    if dur_el is None:
        dur_el = ET.Element("duration")
        ins_idx = 0
        for idx, ch in enumerate(list(note)):
            if ch.tag in ("pitch", "rest", "unpitched"):
                ins_idx = idx + 1
                break
        note.insert(ins_idx, dur_el)
    dur_el.text = str(max(1, int(new_dur)))

    type_el = note.find("type")
    if new_type is not None:
        if type_el is None:
            type_el = ET.Element("type")
            anchor_idx = list(note).index(dur_el) + 1
            voice_el = note.find("voice")
            if voice_el is not None:
                anchor_idx = list(note).index(voice_el) + 1
            note.insert(anchor_idx, type_el)
        type_el.text = new_type

    if new_dots is not None:
        for old_dot in list(note.findall("dot")):
            note.remove(old_dot)
        if new_dots > 0:
            type_el = note.find("type")
            if type_el is not None:
                dot_idx = list(note).index(type_el) + 1
            else:
                voice_el = note.find("voice")
                anchor = voice_el if voice_el is not None else dur_el
                dot_idx = list(note).index(anchor) + 1
            for offset in range(new_dots):
                note.insert(dot_idx + offset, ET.Element("dot"))

    if clear_tuplet:
        for tm in list(note.findall("time-modification")):
            note.remove(tm)


def _primary_beam_text(notes: Sequence[ET.Element]) -> str | None:
    if not notes:
        return None
    beams = notes[0].findall("beam")
    if not beams:
        return None
    for b in beams:
        if b.get("number") in (None, "1"):
            return (b.text or "").strip().lower()
    return (beams[0].text or "").strip().lower()


def _clear_beam_run(note_groups: Sequence[list[ET.Element]], target_idx: int) -> None:
    """Clear ``<beam>`` elements across the contiguous beamed group containing ``target_idx``."""
    cur_beam = _primary_beam_text(note_groups[target_idx])
    if cur_beam is None:
        return
    lo = target_idx
    if cur_beam != "begin":
        while lo > 0:
            prev_beam = _primary_beam_text(note_groups[lo - 1])
            if prev_beam is None:
                break
            lo -= 1
            if prev_beam == "begin":
                break
    hi = target_idx
    if cur_beam != "end":
        while hi + 1 < len(note_groups):
            next_beam = _primary_beam_text(note_groups[hi + 1])
            if next_beam is None:
                break
            hi += 1
            if next_beam == "end":
                break
    for gi in range(lo, hi + 1):
        for n in note_groups[gi]:
            for b_el in list(n.findall("beam")):
                n.remove(b_el)


def _collect_voice_groups(measure: ET.Element) -> tuple[dict[str, list[list[object]]], set[str]]:
    """Return ``(voice_groups, overlap_voices)``.

    Each group is ``[onset, dur, [primary_note, *chord_notes], leading_graces]``.
    """
    pos = 0
    pending_graces: list[ET.Element] = []
    voice_groups: dict[str, list[list[object]]] = {}
    voice_end: dict[str, int] = {}
    overlap_voices: set[str] = set()

    for child in measure:
        if child.tag == "note":
            if child.find("grace") is not None:
                pending_graces.append(child)
                continue
            voice = (child.findtext("voice") or "1").strip() or "1"
            dur_txt = (child.findtext("duration") or "").strip()
            dur = int(dur_txt) if dur_txt.isdigit() else 0
            if child.find("chord") is not None:
                groups = voice_groups.get(voice)
                if groups:
                    groups[-1][2].append(child)
            else:
                if voice in voice_end and pos < voice_end[voice]:
                    overlap_voices.add(voice)
                voice_groups.setdefault(voice, []).append([pos, dur, [child], pending_graces])
                pending_graces = []
                voice_end[voice] = max(voice_end.get(voice, 0), pos + dur)
                pos += dur
        elif child.tag == "backup":
            pending_graces.clear()
            dur_txt = (child.findtext("duration") or "").strip()
            pos = max(0, pos - (int(dur_txt) if dur_txt.isdigit() else 0))
        elif child.tag == "forward":
            pending_graces.clear()
            dur_txt = (child.findtext("duration") or "").strip()
            pos += int(dur_txt) if dur_txt.isdigit() else 0
    return voice_groups, overlap_voices


def _normalize_group_sequence(
    measure: ET.Element,
    groups: list[list[object]],
    expected_dur: int,
    div: int,
    *,
    remove_dropped_from_measure: bool,
) -> list[list[object]]:
    """Run the 3-tier overfull repair on one contiguous voice's note groups."""
    if not groups:
        return groups
    excess = max(int(g[0]) + int(g[1]) for g in groups) - expected_dur
    if excess <= 0:
        return groups

    def _apply_group(
        gi: int,
        new_dur: int,
        new_type: str | None,
        new_dots: int | None,
        *,
        clear_beam: bool,
        clear_tuplet: bool = False,
    ) -> None:
        nonlocal excess
        old_dur = int(groups[gi][1])
        delta = old_dur - new_dur
        groups[gi][1] = new_dur
        for later in groups[gi + 1 :]:
            later[0] = int(later[0]) - delta
        for note in groups[gi][2]:
            _set_note_duration_and_type(note, new_dur, new_type, new_dots, clear_tuplet=clear_tuplet)
        if clear_beam:
            _clear_beam_run([g[2] for g in groups], gi)
        excess = max(int(g[0]) + int(g[1]) for g in groups) - expected_dur

    # Tier 1: Recover missed beam on dotted pairs (e.g. eighth + dotted-eighth -> 16th + dotted-eighth)
    for max_factor in (1, 2):
        if excess <= 0:
            break
        for idx in range(len(groups) - 1):
            if excess <= 0:
                break
            a = groups[idx][2][0]
            b = groups[idx + 1][2][0]
            if (
                a.find("rest") is not None
                or b.find("rest") is not None
                or a.find("time-modification") is not None
                or b.find("time-modification") is not None
            ):
                continue
            a_type = (a.findtext("type") or "").strip()
            b_type = (b.findtext("type") or "").strip()
            a_dots = len(a.findall("dot"))
            b_dots = len(b.findall("dot"))
            a_dur = int(groups[idx][1])
            b_dur = int(groups[idx + 1][1])

            target_idx: int | None = None
            base_type = ""
            undotted_dur = 0
            if a_dots == 0 and b_dots == 1 and a_type == b_type and a_type in _STEP_DOWN_TYPE and a_dur % 2 == 0:
                target_idx, base_type, undotted_dur = idx, a_type, a_dur
            elif a_dots == 1 and b_dots == 0 and a_type == b_type and b_type in _STEP_DOWN_TYPE and b_dur % 2 == 0:
                target_idx, base_type, undotted_dur = idx + 1, b_type, b_dur

            if target_idx is not None:
                half = undotted_dur // 2
                if 0 < half <= max_factor * excess:
                    _apply_group(
                        target_idx,
                        half,
                        _STEP_DOWN_TYPE[base_type],
                        0,
                        clear_beam=True,
                    )

    # Tier 2: Remove spurious dot from a single-dotted note matching excess
    for exact_only in (True, False):
        if excess <= 0:
            break
        for idx, g in enumerate(groups):
            if excess <= 0:
                break
            n = g[2][0]
            if n.find("rest") is not None or n.find("time-modification") is not None:
                continue
            if len(n.findall("dot")) != 1:
                continue
            dur = int(g[1])
            if dur % 3 != 0:
                continue
            dot_val = dur // 3
            if (dot_val == excess) if exact_only else (0 < dot_val <= excess):
                cur_type = (n.findtext("type") or "").strip() or None
                _apply_group(idx, dur - dot_val, cur_type, 0, clear_beam=False)

    # Tier 3a: Step down one undotted note whose halved value equals exact excess
    if excess > 0:
        for idx in range(len(groups) - 1, -1, -1):
            n = groups[idx][2][0]
            if n.find("rest") is not None or n.find("time-modification") is not None:
                continue
            if len(n.findall("dot")) != 0:
                continue
            cur_type = (n.findtext("type") or "").strip()
            dur = int(groups[idx][1])
            if cur_type in _STEP_DOWN_TYPE and dur % 2 == 0 and (dur // 2) == excess:
                _apply_group(
                    idx,
                    dur // 2,
                    _STEP_DOWN_TYPE[cur_type],
                    0,
                    clear_beam=True,
                )
                break

    # Tier 3a-pair: Step down an adjacent pair of identical undotted notes (e.g. 2 eighths -> 2 sixteenths)
    # when halving both equals exact excess, preferring slurred or beamed pairs.
    if excess > 0:
        pair_candidates: list[tuple[int, int, str, int]] = []
        for idx in range(len(groups) - 1):
            a = groups[idx][2][0]
            b = groups[idx + 1][2][0]
            if (
                a.find("rest") is not None
                or b.find("rest") is not None
                or a.find("time-modification") is not None
                or b.find("time-modification") is not None
            ):
                continue
            if len(a.findall("dot")) != 0 or len(b.findall("dot")) != 0:
                continue
            a_type = (a.findtext("type") or "").strip()
            b_type = (b.findtext("type") or "").strip()
            a_dur = int(groups[idx][1])
            b_dur = int(groups[idx + 1][1])
            if a_type != b_type or a_type not in _STEP_DOWN_TYPE or a_dur != b_dur or a_dur % 2 != 0:
                continue
            if a_dur == excess:
                has_slur_pair = (
                    a.find("./notations/slur[@type='start']") is not None
                    and b.find("./notations/slur[@type='stop']") is not None
                )
                has_beam = _primary_beam_text(groups[idx][2]) is not None
                priority = 2 if has_slur_pair else (1 if has_beam else 0)
                pair_candidates.append((priority, idx, a_type, a_dur))
        if pair_candidates:
            _prio, best_idx, p_type, p_dur = max(pair_candidates, key=lambda item: (item[0], item[1]))
            half_dur = p_dur // 2
            stepped_type = _STEP_DOWN_TYPE[p_type]
            _apply_group(best_idx, half_dur, stepped_type, 0, clear_beam=True)
            _apply_group(best_idx + 1, half_dur, stepped_type, 0, clear_beam=True)

    # Tier 3b: Guaranteed barline clamp for any remaining trailing overflow
    if excess <= 0:
        return groups

    kept_groups: list[list[object]] = []
    for idx, g in enumerate(groups):
        onset = int(g[0])
        dur = int(g[1])
        notes = list(g[2])
        if onset >= expected_dur:
            if remove_dropped_from_measure:
                for gn in g[3]:
                    if gn in list(measure):
                        measure.remove(gn)
                for note in notes:
                    if note in list(measure):
                        measure.remove(note)
            continue
        if onset + dur > expected_dur:
            rem = max(1, expected_dur - onset)
            td = _duration_to_type_and_dots(rem, div)
            if td is not None:
                clamped_dur, clamped_type, clamped_dots = rem, td[0], td[1]
            else:
                fb = _largest_standard_type_and_dots(rem, div)
                if fb is not None:
                    clamped_dur, clamped_type, clamped_dots = fb
                else:
                    clamped_dur, clamped_type, clamped_dots = rem, None, None
            for note in notes:
                _set_note_duration_and_type(
                    note,
                    clamped_dur,
                    clamped_type,
                    clamped_dots,
                    clear_tuplet=True,
                )
            _clear_beam_run([gr[2] for gr in groups], idx)
            g[1] = clamped_dur
        kept_groups.append(g)
    return kept_groups


def _rebuild_measure_canonical_voices(
    measure: ET.Element,
    kept_by_voice: dict[str, list[list[object]]],
) -> None:
    """Re-emit ``measure`` in canonical voice-by-voice order with exact ``<backup>``/``<forward>`` elements."""
    leading_meta: list[ET.Element] = []
    other_pre: list[ET.Element] = []
    left_barlines: list[ET.Element] = []
    right_barlines: list[ET.Element] = []
    for ch in list(measure):
        if ch.tag in ("note", "backup", "forward"):
            continue
        if ch.tag == "barline":
            if (ch.get("location") or "right").strip().lower() == "left":
                left_barlines.append(ch)
            else:
                right_barlines.append(ch)
        elif ch.tag in ("print", "attributes") and not other_pre and not left_barlines:
            leading_meta.append(ch)
        else:
            other_pre.append(ch)
    for ch in list(measure):
        measure.remove(ch)

    for ch in leading_meta:
        measure.append(ch)
    for bl in left_barlines:
        measure.append(bl)
    for ch in other_pre:
        measure.append(ch)

    ordered_voices = sorted(
        (v for v, gs in kept_by_voice.items() if gs),
        key=lambda v: (0, int(v)) if v.isdigit() else (1, v),
    )
    prev_span = 0
    for idx, voice in enumerate(ordered_voices):
        groups = kept_by_voice[voice]
        if idx > 0 and prev_span > 0:
            bk = ET.Element("backup")
            ET.SubElement(bk, "duration").text = str(prev_span)
            measure.append(bk)
        cursor = 0
        for g in groups:
            onset = int(g[0])
            dur = int(g[1])
            if onset > cursor:
                fw = ET.Element("forward")
                ET.SubElement(fw, "duration").text = str(onset - cursor)
                measure.append(fw)
                cursor = onset
            for gn in g[3]:
                measure.append(gn)
            for n in g[2]:
                measure.append(n)
            cursor += dur
        prev_span = cursor

    for bl in right_barlines:
        measure.append(bl)


def _normalize_overfull_measure(measure: ET.Element, expected_dur: int, div: int) -> bool:
    """Repair OMR over-duration glitches so a measure never overflows ``expected_dur`` ticks."""
    if expected_dur <= 0 or _is_rest_only_measure(measure):
        return False

    reconciled = _reconcile_duration_type_mismatches(measure, div)
    voice_groups, overlap_voices = _collect_voice_groups(measure)
    if not voice_groups:
        return reconciled

    is_multivoice = (
        len(voice_groups) > 1
        or measure.find("backup") is not None
        or measure.find("forward") is not None
    )
    m_num = measure.get("number", "?")

    if not is_multivoice:
        any_modified = reconciled
        for voice, groups in voice_groups.items():
            old_end = max(int(g[0]) + int(g[1]) for g in groups)
            if old_end <= expected_dur:
                continue
            kept = _normalize_group_sequence(
                measure,
                groups,
                expected_dur,
                div,
                remove_dropped_from_measure=True,
            )
            new_end = max((int(g[0]) + int(g[1]) for g in kept), default=0)
            any_modified = True
            log.debug(
                "Normalized overfull measure %s voice %s (%d -> %d ticks, limit=%d, div=%d)",
                m_num,
                voice,
                old_end,
                new_end,
                expected_dur,
                div,
            )
        return any_modified

    needs_repair = bool(overlap_voices)
    if not needs_repair:
        for groups in voice_groups.values():
            raw_end = max(int(g[0]) + int(g[1]) for g in groups)
            seq_sum = sum(int(g[1]) for g in groups)
            if raw_end > expected_dur or seq_sum > expected_dur:
                needs_repair = True
                break
    if not needs_repair:
        return reconciled

    kept_by_voice: dict[str, list[list[object]]] = {}
    for voice, groups in voice_groups.items():
        seq_sum = sum(int(g[1]) for g in groups)
        raw_end = max(int(g[0]) + int(g[1]) for g in groups)
        if voice not in overlap_voices and raw_end <= expected_dur and seq_sum <= expected_dur:
            kept_by_voice[voice] = groups
            continue

        lead = max(0, int(groups[0][0]))
        if lead + seq_sum > expected_dur:
            lead = 0
        cursor = lead
        for g in groups:
            g[0] = cursor
            cursor += int(g[1])

        kept = _normalize_group_sequence(
            measure,
            groups,
            expected_dur,
            div,
            remove_dropped_from_measure=False,
        )
        kept_by_voice[voice] = kept
        new_end = max((int(g[0]) + int(g[1]) for g in kept), default=0)
        log.debug(
            "Rebuilt multi-voice measure %s voice %s (%d -> %d ticks, limit=%d, div=%d)",
            m_num,
            voice,
            raw_end,
            new_end,
            expected_dur,
            div,
        )

    _rebuild_measure_canonical_voices(measure, kept_by_voice)
    return True


def _measure_quarter_duration(measure: ET.Element, div: int) -> Fraction | None:
    if _is_rest_only_measure(measure):
        return None
    voice_totals: dict[str, int] = {}
    for note in measure.findall("note"):
        if note.find("chord") is not None or note.find("grace") is not None:
            continue
        dur_txt = (note.findtext("duration") or "").strip()
        if not dur_txt.isdigit():
            continue
        dur = int(dur_txt)
        voice = (note.findtext("voice") or "1").strip() or "1"
        voice_totals[voice] = voice_totals.get(voice, 0) + dur
    if not voice_totals:
        return None
    chosen = voice_totals["1"] if "1" in voice_totals else max(voice_totals.values())
    if chosen <= 0:
        return None
    return Fraction(chosen, max(1, div))
