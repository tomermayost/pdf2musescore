"""MusicXML pitch transposition, clef override/extraction, and courtesy accidentals."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET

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
