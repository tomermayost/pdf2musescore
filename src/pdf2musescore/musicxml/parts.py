"""MusicXML instrument metadata, unpitched percussion normalization, and score option application."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET

from musicxml_instruments import (
    Transposition,
    apply_to_score_part,
    is_unpitched_percussion_label,
    resolve_instrument,
)
from musicxml_instruments import sync_part_transpose as _lib_sync_part_transpose

from ..instrument_names import InstrumentPlaybackProfile, abbreviate_instrument_name
from ..options import ConversionOptions
from .pitch_clef import (
    _extract_first_clef,
    add_courtesy_accidentals,
    apply_clef_override,
    reconcile_part_octave_clefs_and_profile,
    transpose_score,
)
from .xml_utils import strip_layout_breaks

log = logging.getLogger(__name__)


def set_score_part_instrument(
    score_part: ET.Element,
    instrument_name: str,
    *,
    abbreviation: str | None = None,
    clef: tuple[str, str] | None = None,
    pitched_channel_index: int = 0,
    section_strings: bool = False,
) -> tuple[InstrumentPlaybackProfile, bool]:
    """Write consistent ``<part-name>``, ``<part-abbreviation>``, ``<score-instrument>``, and ``<midi-instrument>``."""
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
    part: ET.Element | None,
    profile: InstrumentPlaybackProfile,
) -> bool:
    """Write or clear ``<transpose>`` in ``part``'s first measure ``<attributes>`` for playback."""
    eff_profile = reconcile_part_octave_clefs_and_profile(part, profile)
    return _lib_sync_part_transpose(
        part,
        Transposition(
            diatonic=eff_profile.diatonic,
            chromatic=eff_profile.chromatic,
            octave_change=eff_profile.octave_change,
            fifths_shift=eff_profile.fifths_shift,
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
    score_part: ET.Element | None,
    part: ET.Element | None,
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
    cur_clef_oct = 0
    converted = 0
    clef_flips_removed = 0

    for mi, measure in enumerate(measures):
        # 1. Walk child-by-child so mid-measure clef/octave-change updates apply immediately
        #    while preserving each note's visual staff position (line/space).
        for child in measure:
            if child.tag == "attributes":
                for c_el in child.findall("clef"):
                    if c_el.get("number") in (None, "1"):
                        sign = (c_el.findtext("sign") or "").strip()
                        line = (c_el.findtext("line") or "").strip()
                        if sign and line:
                            cur_clef = (sign, line)
                            oct_txt = (c_el.findtext("clef-octave-change") or "").strip()
                            try:
                                cur_clef_oct = int(oct_txt) if oct_txt else 0
                            except ValueError:
                                cur_clef_oct = 0
            elif child.tag == "note":
                if child.find("rest") is not None:
                    continue
                for acc in list(child.findall("accidental")):
                    child.remove(acc)
                pitch_el = child.find("pitch")
                if pitch_el is None:
                    continue
                step = (pitch_el.findtext("step") or "").strip().upper()
                oct_txt = (pitch_el.findtext("octave") or "").strip()
                if step not in _PERC_STEP_IDX or not oct_txt.lstrip("+-").isdigit():
                    continue
                bottom_diatonic = (
                    30
                    if cur_clef[0].lower() == "percussion"
                    else _CLEF_BOTTOM_DIATONIC.get(cur_clef, 30)
                )
                written_octave = int(oct_txt) - cur_clef_oct
                pos = max(-4, min(12, (written_octave * 7 + _PERC_STEP_IDX[step]) - bottom_diatonic))
                canon = 30 + pos
                d_oct, d_step_i = divmod(canon, 7)
                d_step = _PERC_STEPS[d_step_i]

                unpitched = ET.Element("unpitched")
                ET.SubElement(unpitched, "display-step").text = d_step
                ET.SubElement(unpitched, "display-octave").text = str(d_oct)
                p_idx = list(child).index(pitch_el)
                child.remove(pitch_el)
                child.insert(p_idx, unpitched)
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
                oct_el = c_el.find("clef-octave-change")
                if oct_el is not None:
                    c_el.remove(oct_el)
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


def apply_score_options(
    root: ET.Element,
    options: ConversionOptions | None,
    *,
    preserve_break_indices: set[int] | None = None,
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
