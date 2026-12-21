"""MusicXML pitch transposition, clef override/extraction, and courtesy accidentals."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

from ..instrument_names import InstrumentPlaybackProfile
from ..sections import has_section_heading
from ..xml_common import fifths_to_key_alters

log = logging.getLogger(__name__)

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
_ALTER_TO_ACCIDENTAL: dict[int, str] = {
    -2: "flat-flat",
    -1: "flat",
    0: "natural",
    1: "sharp",
    2: "double-sharp",
}
_NOTE_AFTER_ACCIDENTAL = frozenset(
    {"time-modification", "stem", "notehead", "notehead-text", "staff", "beam", "notations", "lyric", "play"}
)


def strip_stale_accidentals(target: ET.Element | Sequence[ET.Element]) -> int:
    """Remove non-cautionary ``<accidental>`` children from ``<note>`` elements in ``target``."""
    containers: Sequence[ET.Element] = (target,) if isinstance(target, ET.Element) else target
    removed = 0
    for container in containers:
        notes = (container,) if container.tag == "note" else container.findall(".//note")
        for note in notes:
            for acc in list(note.findall("accidental")):
                if (acc.get("cautionary") or "").strip().lower() != "yes":
                    note.remove(acc)
                    removed += 1
    if removed:
        log.debug("Stripped %d stale non-cautionary <accidental> tag(s)", removed)
    return removed


def _parse_clef_octave_change(clef_el: ET.Element) -> int:
    txt = (clef_el.findtext("clef-octave-change") or "").strip()
    if not txt:
        return 0
    try:
        return int(txt)
    except ValueError:
        return 0


def _set_clef_octave_change(clef_el: ET.Element, target_oct: int) -> None:
    existing = clef_el.find("clef-octave-change")
    if target_oct == 0:
        if existing is not None:
            clef_el.remove(existing)
        return
    if existing is not None:
        existing.text = str(target_oct)
        return
    oct_el = ET.Element("clef-octave-change")
    oct_el.text = str(target_oct)
    line_el = clef_el.find("line")
    if line_el is not None:
        clef_el.insert(list(clef_el).index(line_el) + 1, oct_el)
    else:
        clef_el.append(oct_el)


def _shift_note_pitch_octave(note: ET.Element, delta_oct: int) -> bool:
    if delta_oct == 0 or note.find("rest") is not None:
        return False
    pitch = note.find("pitch")
    if pitch is None:
        return False
    oct_el = pitch.find("octave")
    if oct_el is None:
        return False
    oct_txt = (oct_el.text or "").strip()
    if not oct_txt.lstrip("+-").isdigit():
        return False
    oct_el.text = str(int(oct_txt) + delta_oct)
    return True


def reconcile_part_octave_clefs_and_profile(
    part: ET.Element | None,
    profile: InstrumentPlaybackProfile,
) -> InstrumentPlaybackProfile:
    """Normalize inconsistent primary ``<clef-octave-change>`` tags across ``part`` and guard double-octave playback."""
    if part is None:
        return profile

    cur_clef_el: ET.Element | None = None
    cur_sign: str | None = None
    cur_line: str | None = None
    cur_oct = 0
    cur_notes: list[ET.Element] = []
    clef_segments: list[tuple[ET.Element, str, str, int, list[ET.Element]]] = []

    for measure in part.findall("measure"):
        for child in measure:
            if child.tag == "attributes":
                for clef_el in child.findall("clef"):
                    if clef_el.get("number") not in (None, "1"):
                        continue
                    sign = (clef_el.findtext("sign") or "").strip()
                    line = (clef_el.findtext("line") or "").strip()
                    if not (sign and line):
                        continue
                    if cur_clef_el is not None:
                        clef_segments.append(
                            (cur_clef_el, cur_sign or "", cur_line or "", cur_oct, cur_notes)
                        )
                    cur_clef_el = clef_el
                    cur_sign = sign
                    cur_line = line
                    cur_oct = _parse_clef_octave_change(clef_el)
                    cur_notes = []
            elif child.tag == "note" and cur_clef_el is not None:
                if child.find("rest") is not None or child.find("unpitched") is not None:
                    continue
                if child.find("pitch") is None:
                    continue
                if (child.findtext("staff") or "1").strip() != "1":
                    continue
                cur_notes.append(child)

    if cur_clef_el is not None:
        clef_segments.append(
            (cur_clef_el, cur_sign or "", cur_line or "", cur_oct, cur_notes)
        )

    if not clef_segments:
        active_clef_oct = 0
    else:
        distinct_octs = {seg[3] for seg in clef_segments}
        if len(distinct_octs) == 1:
            active_clef_oct = next(iter(distinct_octs))
        else:
            note_weights: Counter[int] = Counter()
            seg_weights: Counter[int] = Counter()
            first_seen: dict[int, int] = {}
            for seg_idx, (_el, _s, _l, oct_val, seg_notes) in enumerate(clef_segments):
                note_weights[oct_val] += len(seg_notes)
                seg_weights[oct_val] += 1
                first_seen.setdefault(oct_val, seg_idx)

            use_note_weights = any(v > 0 for v in note_weights.values())
            weights = note_weights if use_note_weights else seg_weights
            target_oct = max(
                distinct_octs,
                key=lambda o: (weights[o], o == profile.octave_change, -first_seen[o]),
            )

            clef_note_weights: Counter[tuple[str, str]] = Counter()
            clef_seg_weights: Counter[tuple[str, str]] = Counter()
            for _el, sign, line, oct_val, seg_notes in clef_segments:
                if oct_val == target_oct:
                    clef_note_weights[(sign, line)] += len(seg_notes)
                    clef_seg_weights[(sign, line)] += 1
            consensus_clef = max(
                clef_seg_weights.keys(),
                key=lambda cl: (clef_note_weights[cl], clef_seg_weights[cl]),
            )

            normalized_segs = 0
            shifted_notes = 0
            for clef_el, sign, line, seg_oct, seg_notes in clef_segments:
                if seg_oct == target_oct:
                    continue
                if (sign, line) == consensus_clef or seg_oct in (0, profile.octave_change):
                    _set_clef_octave_change(clef_el, target_oct)
                    delta_oct = target_oct - seg_oct
                    for note in seg_notes:
                        if _shift_note_pitch_octave(note, delta_oct):
                            shifted_notes += 1
                    normalized_segs += 1

            active_clef_oct = target_oct
            if normalized_segs:
                log.info(
                    "Reconciled octave clefs on %s to clef-octave-change=%d "
                    "(normalized %d segment(s), shifted %d note(s))",
                    part.get("id", "?"),
                    target_oct,
                    normalized_segs,
                    shifted_notes,
                )

    eff_oct = (
        0
        if (profile.octave_change != 0 and active_clef_oct == profile.octave_change)
        else profile.octave_change
    )
    if eff_oct != profile.octave_change:
        log.debug(
            "Suppressing duplicate <octave-change>%d on %s (active clef already has clef-octave-change=%d)",
            profile.octave_change,
            part.get("id", "?"),
            active_clef_oct,
        )
        return replace(profile, octave_change=eff_oct)
    return profile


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
    strip_stale_accidentals(root)
    return root


def apply_clef_override(root: ET.Element, clef_override: str) -> ET.Element:
    """Force the primary staff clef across the score ('treble', 'bass', 'alto', 'tenor')."""
    key = (clef_override or "auto").strip().lower()
    if key == "auto" or key not in _CLEF_MAP:
        return root
    sign_val, line_val = _CLEF_MAP[key]
    parts = root.findall("part") or [root]
    removed_mid_score = 0
    shifted_notes = 0

    for part in parts:
        measures = part.findall("measure")
        if not measures and part is root:
            measures = root.findall(".//measure")
        if not measures:
            continue

        cur_clef_oct = 0
        kept_m1_clef = False
        for mi, measure in enumerate(measures):
            for child in list(measure):
                if child.tag == "attributes":
                    for clef_el in list(child.findall("clef")):
                        if clef_el.get("number") not in (None, "1"):
                            continue
                        cur_clef_oct = _parse_clef_octave_change(clef_el)
                        if mi == 0 and not kept_m1_clef:
                            sign_el = clef_el.find("sign")
                            if sign_el is None:
                                sign_el = ET.SubElement(clef_el, "sign")
                            sign_el.text = sign_val
                            line_el = clef_el.find("line")
                            if line_el is None:
                                line_el = ET.SubElement(clef_el, "line")
                            line_el.text = line_val
                            _set_clef_octave_change(clef_el, 0)
                            kept_m1_clef = True
                        else:
                            child.remove(clef_el)
                            removed_mid_score += 1
                    if len(child) == 0:
                        measure.remove(child)
                elif child.tag == "note" and cur_clef_oct != 0:
                    staff_txt = (child.findtext("staff") or "1").strip()
                    if staff_txt == "1" and _shift_note_pitch_octave(child, -cur_clef_oct):
                        shifted_notes += 1

        if not kept_m1_clef:
            m1 = measures[0]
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

    if removed_mid_score or shifted_notes:
        log.info(
            "Applied clef override %s (%s/%s): removed %d mid-score clef change(s), shifted %d octave-clef note(s)",
            key,
            sign_val,
            line_val,
            removed_mid_score,
            shifted_notes,
        )
    return root


def extract_part_initial_clef(part: ET.Element | None) -> tuple[str, str] | None:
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


def _extract_first_clef(root: ET.Element, part_id: str) -> tuple[str, str] | None:
    part = root.find(f"./part[@id='{part_id}']")
    return extract_part_initial_clef(part)


def add_courtesy_accidentals(root: ET.Element) -> int:
    """Emit cautionary ``<accidental>`` tags when a note returns to the key signature after an alteration."""
    added = 0
    for part in root.findall("part"):
        key_alters = fifths_to_key_alters(0)
        prev_altered: set[tuple[str, str]] = set()
        for mi, measure in enumerate(part.findall("measure")):
            if mi > 0 and has_section_heading(measure):
                prev_altered.clear()
            fifths_txt = measure.findtext("./attributes/key/fifths")
            if fifths_txt is not None and fifths_txt.strip().lstrip("+-").isdigit():
                key_alters = fifths_to_key_alters(int(fifths_txt.strip()))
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
