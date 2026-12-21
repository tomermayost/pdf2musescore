"""Semantic MusicXML tokenizer and OMR-NED evaluator.

Inspired by upstream ``liebharc/homr``'s ``validation/ned_score.py`` and
``validation/show_diff.py``, adapted as a zero-extra-dependency module for
``pdf2musescore`` unit, invariant, and end-to-end benchmark tests.

Computes Normalized Edit Distance (OMR-NED):

    OMR-NED = edit_distance(expected_tokens, actual_tokens) / (N_ref + N_pred)

along with five component-level NEDs (``rhythm``, ``pitch``, ``lift``,
``articulation``, ``slur``) and structured per-token alignment events for
regression diffing and confusion-matrix reporting.
"""

from __future__ import annotations

import copy
import difflib
import logging
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, TypedDict

log = logging.getLogger(__name__)

_MAX_MXL_XML_BYTES = 50 * 1024 * 1024

try:  # Optional C accelerator when installed in .[benchmark]
    import editdistance as _editdistance  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional accelerator
    _editdistance = None

_STEP_ORDER = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")
_ALTER_TO_LIFT = {
    -2: "double-flat",
    -1: "flat",
    0: "natural",
    1: "sharp",
    2: "double-sharp",
}
_ACCIDENTAL_TO_LIFT = {
    "double-flat": "double-flat",
    "flat-flat": "double-flat",
    "flat": "flat",
    "natural": "natural",
    "sharp": "sharp",
    "double-sharp": "double-sharp",
    "sharp-sharp": "double-sharp",
}
_UNRELIABLE_ARTICULATIONS = frozenset({"staccato", "staccatissimo", "turn", "inverted-turn"})
_EMPTY = "_"


@dataclass(frozen=True)
class ScoreConfig:
    """Configuration controlling MusicXML semantic normalization and scoring."""

    notes_and_rests_only: bool = False
    ignore_articulation: bool = False
    ignore_unreliable_articulation: bool = False
    ignore_slur: bool = False
    ignore_barlines: bool = False
    ignore_structural: bool = False
    normalize_key_accidentals: bool = True
    infer_missing_alter: bool = False


@dataclass(frozen=True)
class MusicalToken:
    """Normalized musical symbol with five independent scoring fields."""

    rhythm: str
    pitch: str = _EMPTY
    lift: str = _EMPTY
    articulation: str = _EMPTY
    slur: str = _EMPTY

    def to_compact(self) -> str:
        parts = [self.rhythm]
        for val in (self.pitch, self.lift, self.articulation, self.slur):
            if val != _EMPTY:
                parts.append(val)
        return " ".join(parts)

    def key_tuple(self) -> tuple[str, str, str, str, str]:
        return (self.rhythm, self.pitch, self.lift, self.articulation, self.slur)


@dataclass
class NedResult:
    """OMR-NED summary across full token stream and five musical components."""

    ned: float
    distance: int
    expected_len: int
    actual_len: int
    rhythm_ned: float
    pitch_ned: float
    lift_ned: float
    articulation_ned: float
    slur_ned: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TokenEvent(TypedDict):
    """Single alignment operation between an expected and actual MusicalToken."""

    staff: str
    event_type: str  # 'match' | 'delete' | 'insert' | 'substitute'
    exp_rhythm: str | None
    exp_pitch: str | None
    exp_lift: str | None
    exp_articulation: str | None
    exp_slur: str | None
    act_rhythm: str | None
    act_pitch: str | None
    act_lift: str | None
    act_articulation: str | None
    act_slur: str | None


def _fifths_to_alters(fifths: int) -> dict[str, int]:
    alters: dict[str, int] = {}
    if fifths > 0:
        for step in _SHARP_ORDER[: min(fifths, 7)]:
            alters[step] = 1
    elif fifths < 0:
        for step in _FLAT_ORDER[: min(-fifths, 7)]:
            alters[step] = -1
    return alters


def _note_rhythm(note: ET.Element, is_rest: bool, is_grace: bool) -> str:
    prefix = "grace" if is_grace else ("rest" if is_rest else "note")
    if is_rest:
        rest_el = note.find("rest")
        if rest_el is not None and rest_el.get("measure") == "yes":
            return "rest_measure"
    note_type = (note.findtext("type") or "").strip().lower()
    if not note_type:
        dur = (note.findtext("duration") or "").strip()
        note_type = f"dur{dur}" if dur else "unknown"
    dots = "." * len(note.findall("dot"))
    tm = note.find("time-modification")
    tuplet = ""
    if tm is not None:
        actual = (tm.findtext("actual-notes") or "").strip()
        normal = (tm.findtext("normal-notes") or "").strip()
        if actual and normal and actual != normal:
            tuplet = f"_{actual}in{normal}"
    return f"{prefix}_{note_type}{dots}{tuplet}"


def _note_pitch(note: ET.Element) -> tuple[str, int | None, tuple[int, int, int]]:
    """Return ``(pitch_str, alter_int_or_none, sort_key)``."""
    pitch_el = note.find("pitch")
    if pitch_el is not None:
        step = (pitch_el.findtext("step") or "").strip().upper()
        octave_txt = (pitch_el.findtext("octave") or "").strip()
        alter_txt = (pitch_el.findtext("alter") or "").strip()
        alter: int | None = None
        if alter_txt:
            try:
                alter = int(round(float(alter_txt)))
            except ValueError:
                alter = None
        try:
            oct_int = int(octave_txt)
        except ValueError:
            oct_int = 0
        if step and octave_txt:
            return (
                f"{step}{octave_txt}",
                alter,
                (oct_int, _STEP_ORDER.get(step, 0), alter or 0),
            )
    unpitched = note.find("unpitched")
    if unpitched is not None:
        step = (unpitched.findtext("display-step") or "").strip().upper()
        octave_txt = (unpitched.findtext("display-octave") or "").strip()
        if step and octave_txt:
            try:
                oct_int = int(octave_txt)
            except ValueError:
                oct_int = 0
            return (f"U:{step}{octave_txt}", None, (oct_int, _STEP_ORDER.get(step, 0), 0))
    return (_EMPTY, None, (0, 0, 0))


def _note_lift(
    note: ET.Element,
    pitch: str,
    alter: int | None,
    key_alters: dict[str, int],
    measure_alters: dict[str, int],
    normalize_key_accidentals: bool,
    infer_missing_alter: bool = False,
) -> str:
    acc_txt = (note.findtext("accidental") or "").strip().lower()
    if not normalize_key_accidentals:
        if acc_txt:
            return _ACCIDENTAL_TO_LIFT.get(acc_txt, acc_txt)
        if alter is not None and alter != 0:
            return _ALTER_TO_LIFT.get(alter, str(alter))
        return _EMPTY

    if pitch == _EMPTY or pitch.startswith("U:"):
        return _EMPTY

    # Per the MusicXML 4.0 spec, an absent <alter> means 0 (natural); <accidental>
    # is visual display only. Key/measure inference is strictly opt-in for legacy files.
    effective_alter: int
    if alter is not None:
        effective_alter = alter
    elif infer_missing_alter:
        step = pitch[0]
        if acc_txt in _ACCIDENTAL_TO_LIFT:
            rev = {v: k for k, v in _ALTER_TO_LIFT.items()}
            effective_alter = rev[_ACCIDENTAL_TO_LIFT[acc_txt]]
        elif pitch in measure_alters:
            effective_alter = measure_alters[pitch]
        else:
            effective_alter = key_alters.get(step, 0)
    else:
        effective_alter = 0

    measure_alters[pitch] = effective_alter
    if effective_alter == 0:
        return _EMPTY
    return _ALTER_TO_LIFT.get(effective_alter, str(effective_alter))


def _note_articulations(note: ET.Element, config: ScoreConfig) -> str:
    if config.ignore_articulation:
        return _EMPTY
    marks: set[str] = set()
    for notations in note.findall("notations"):
        for container_tag in ("articulations", "ornaments"):
            container = notations.find(container_tag)
            if container is None:
                continue
            for child in container:
                if child.get("print-object") == "no":
                    continue
                tag = child.tag.lower()
                if config.ignore_unreliable_articulation and tag in _UNRELIABLE_ARTICULATIONS:
                    continue
                marks.add(tag)
        for fermata in notations.findall("fermata"):
            if fermata.get("print-object") != "no":
                marks.add("fermata")
        for arpeg in notations.findall("arpeggiate"):
            if arpeg.get("print-object") != "no":
                marks.add("arpeggiate")
    return "+".join(sorted(marks)) if marks else _EMPTY


def _note_slur_and_tie(note: ET.Element, config: ScoreConfig) -> str:
    if config.ignore_slur:
        return _EMPTY
    marks: set[str] = set()
    for tie in note.findall("tie"):
        t = (tie.get("type") or "").strip().lower()
        if t in ("start", "stop"):
            marks.add(f"tie_{t}")
    for notations in note.findall("notations"):
        for tied in notations.findall("tied"):
            t = (tied.get("type") or "").strip().lower()
            if t in ("start", "stop"):
                marks.add(f"tie_{t}")
        for slur in notations.findall("slur"):
            t = (slur.get("type") or "").strip().lower()
            if t in ("start", "stop"):
                marks.add(f"slur_{t}")
    return "+".join(sorted(marks)) if marks else _EMPTY


def _barline_token(barline: ET.Element) -> MusicalToken | None:
    repeat = barline.find("repeat")
    ending = barline.find("ending")
    style = (barline.findtext("bar-style") or "").strip().lower()
    parts: list[str] = []
    if repeat is not None:
        direction = (repeat.get("direction") or "").strip().lower()
        if direction:
            parts.append(f"repeat_{direction}")
    if ending is not None:
        etype = (ending.get("type") or "").strip().lower()
        enum = (ending.get("number") or "").strip()
        if etype:
            parts.append(f"ending_{etype}_{enum}" if enum else f"ending_{etype}")
    if not parts and style in ("light-heavy", "light-light", "heavy-light", "heavy-heavy"):
        parts.append(style)
    if not parts:
        return None
    return MusicalToken(rhythm="barline:" + "+".join(parts))


def _read_mxl_root(path: Path) -> ET.Element:
    """Extract and parse the primary MusicXML document from a compressed ``.mxl`` archive."""
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        target_name: str | None = None
        if "META-INF/container.xml" in names:
            container_raw = zf.read("META-INF/container.xml")
            container = ET.fromstring(container_raw)
            for el in container.iter():
                if el.tag.endswith("rootfile"):
                    fp = (el.get("full-path") or "").strip().lstrip("/")
                    if fp and ".." not in Path(fp).parts and fp in names:
                        target_name = fp
                        break
        if target_name is None:
            for name in names:
                lower = name.lower()
                if lower.startswith("meta-inf/") or ".." in Path(name).parts:
                    continue
                if lower.endswith((".musicxml", ".xml")):
                    target_name = name
                    break
        if target_name is None:
            raise ValueError(f"No MusicXML entry found inside MXL archive: {path.name}")
        info = zf.getinfo(target_name)
        if info.file_size > _MAX_MXL_XML_BYTES:
            raise ValueError(f"MXL entry {target_name!r} exceeds size limit ({info.file_size} bytes)")
        xml_bytes = zf.read(target_name)
    return ET.fromstring(xml_bytes)


def _parse_path(path: Path) -> ET.Element:
    if path.suffix.lower() == ".mxl" or zipfile.is_zipfile(path):
        return _read_mxl_root(path)
    return ET.parse(path).getroot()


def _coerce_root(xml_or_root: str | bytes | Path | ET.Element) -> ET.Element:
    if isinstance(xml_or_root, ET.Element):
        return xml_or_root
    if isinstance(xml_or_root, Path):
        return _parse_path(xml_or_root)
    if isinstance(xml_or_root, bytes):
        return ET.fromstring(xml_or_root)
    if not xml_or_root.lstrip().startswith("<"):
        cand = Path(xml_or_root)
        if cand.is_file():
            return _parse_path(cand)
    return ET.fromstring(xml_or_root)


def slice_musicxml_score(
    xml_or_root: str | bytes | Path | ET.Element,
    *,
    part_indices: Sequence[int] | None = None,
    measure_range: tuple[int, int] | None = None,
) -> ET.Element:
    """Return a deep-copied subset of parts (0-based) and/or 1-based measure slice ``(1, end)``."""
    root = copy.deepcopy(_coerce_root(xml_or_root))
    all_parts = root.findall("part")
    if part_indices is not None:
        if not part_indices:
            raise ValueError("part_indices must not be empty")
        bad = [i for i in part_indices if i < 0 or i >= len(all_parts)]
        if bad:
            raise ValueError(
                f"part_indices {bad} out of range for score with {len(all_parts)} part(s)"
            )
        keep_idx = set(part_indices)
        keep_ids: set[str] = set()
        for idx, part in enumerate(all_parts):
            if idx in keep_idx:
                pid = part.get("id")
                if pid:
                    keep_ids.add(pid)
            else:
                root.remove(part)
        part_list = root.find("part-list")
        if part_list is not None:
            for child in list(part_list):
                if child.tag == "score-part" and child.get("id") not in keep_ids:
                    part_list.remove(child)
                elif child.tag == "part-group":
                    part_list.remove(child)

    if measure_range is not None:
        start_m, end_m = measure_range
        if start_m != 1:
            raise ValueError(
                f"measure_range must start at 1 to preserve opening attributes (got {measure_range})"
            )
        if end_m < start_m:
            raise ValueError(f"Invalid measure_range {measure_range}: end < start")
        for part in root.findall("part"):
            measures = part.findall("measure")
            for idx, m in enumerate(measures, start=1):
                if idx < start_m or idx > end_m:
                    part.remove(m)
    return root


def musicxml_to_staff_tokens(
    xml_or_root: str | bytes | Path | ET.Element,
    config: ScoreConfig = ScoreConfig(),
) -> list[tuple[str, list[MusicalToken]]]:
    """Convert a MusicXML score into ordered ``(staff_id, tokens)`` streams.

    Multi-staff parts (such as piano grand staves) are split into separate
    per-staff streams (``P1:S1``, ``P1:S2``) with canonicalized chord ordering.
    """
    root = _coerce_root(xml_or_root)
    result: list[tuple[str, list[MusicalToken]]] = []

    for part_idx, part in enumerate(root.findall("part"), start=1):
        part_id = part.get("id") or f"P{part_idx}"
        declared_staves = 1
        for st_el in part.findall("./measure/attributes/staves"):
            txt = (st_el.text or "").strip()
            if txt.isdigit():
                declared_staves = max(declared_staves, int(txt))
        for note_st in part.findall("./measure/note/staff"):
            txt = (note_st.text or "").strip()
            if txt.isdigit():
                declared_staves = max(declared_staves, int(txt))

        staff_tokens: dict[int, list[MusicalToken]] = {
            s: [] for s in range(1, declared_staves + 1)
        }
        key_alters: dict[int, dict[str, int]] = {
            s: {} for s in range(1, declared_staves + 1)
        }

        divisions = 1
        for measure in part.findall("measure"):
            measure_alters: dict[int, dict[str, int]] = {
                s: {} for s in range(1, declared_staves + 1)
            }
            cursor = Fraction(0)
            zero_sub = 0
            current_chord_onset: tuple[Fraction, int] = (Fraction(0), 0)
            grace_seq = 0
            seq_idx = 0

            # Collect per-staff chronological events so multi-voice <backup>/<forward>
            # serialization order (beat-by-beat vs voice-by-voice) normalizes identically.
            # Tuple layout: (onset, zero_sub, prio, sub_order, sort_key, tie_break, kind, payload)
            # prio: 0 = left barline, 1 = attributes/middle barline, 2 = grace note, 3 = note
            staff_events: dict[int, list[tuple[Any, ...]]] = {
                s: [] for s in range(1, declared_staves + 1)
            }
            trailing_barlines: list[MusicalToken] = []

            def _parse_dur(el: ET.Element) -> tuple[bool, int]:
                dur_txt = (el.findtext("duration") or "").strip()
                if not dur_txt:
                    return False, 0
                try:
                    return True, max(0, int(round(float(dur_txt))))
                except ValueError:
                    return False, 0

            for child in measure:
                tag = child.tag
                if tag == "attributes":
                    div_txt = (child.findtext("divisions") or "").strip()
                    if div_txt:
                        try:
                            div_val = int(round(float(div_txt)))
                            if div_val > 0:
                                divisions = div_val
                        except ValueError:
                            pass

                    for key_el in child.findall("key"):
                        fifths_txt = (key_el.findtext("fifths") or "").strip()
                        try:
                            fifths = int(fifths_txt)
                        except ValueError:
                            continue
                        st_attr = key_el.get("number")
                        targets = (
                            [int(st_attr)]
                            if st_attr and st_attr.isdigit() and int(st_attr) in key_alters
                            else list(key_alters)
                        )
                        alters = _fifths_to_alters(fifths)
                        seq_idx += 1
                        for s in targets:
                            staff_events[s].append(
                                (cursor, zero_sub, 1, seq_idx, (0, 0, 0), (), "key", (fifths, alters))
                            )

                    if not config.notes_and_rests_only and not config.ignore_structural:
                        for time_el in child.findall("time"):
                            beats = (time_el.findtext("beats") or "").strip()
                            btype = (time_el.findtext("beat-type") or "").strip()
                            if beats and btype:
                                seq_idx += 1
                                tok = MusicalToken(rhythm=f"time:{beats}/{btype}")
                                for s in staff_tokens:
                                    staff_events[s].append(
                                        (cursor, zero_sub, 1, seq_idx, (0, 0, 0), (), "token", tok)
                                    )
                        for clef_el in child.findall("clef"):
                            sign = (clef_el.findtext("sign") or "").strip().upper()
                            line = (clef_el.findtext("line") or "").strip()
                            oct_ch = (clef_el.findtext("clef-octave-change") or "").strip()
                            if not sign:
                                continue
                            st_attr = clef_el.get("number")
                            st_num = int(st_attr) if st_attr and st_attr.isdigit() else 1
                            st_num = st_num if st_num in staff_tokens else 1
                            suffix = f"_{oct_ch}" if oct_ch and oct_ch != "0" else ""
                            seq_idx += 1
                            staff_events[st_num].append(
                                (
                                    cursor,
                                    zero_sub,
                                    1,
                                    seq_idx,
                                    (0, 0, 0),
                                    (),
                                    "token",
                                    MusicalToken(rhythm=f"clef:{sign}{line}{suffix}"),
                                )
                            )

                elif tag == "note":
                    is_chord = child.find("chord") is not None
                    is_grace = child.find("grace") is not None
                    if is_grace:
                        if not is_chord:
                            grace_seq += 1
                        note_onset = cursor
                        note_zsub = zero_sub
                        prio = 2
                        sub_order = grace_seq
                    else:
                        has_dur, dur = _parse_dur(child)
                        if not is_chord:
                            if not has_dur:
                                zero_sub += 1
                            current_chord_onset = (cursor, zero_sub)
                            if dur > 0:
                                cursor += Fraction(dur, divisions)
                                zero_sub = 0
                        note_onset, note_zsub = current_chord_onset
                        prio = 3
                        sub_order = 0

                    if child.get("print-object") == "no":
                        continue

                    st_txt = (child.findtext("staff") or "").strip()
                    st_num = int(st_txt) if st_txt.isdigit() and int(st_txt) in staff_tokens else 1
                    is_rest = child.find("rest") is not None
                    rhythm = _note_rhythm(child, is_rest=is_rest, is_grace=is_grace)
                    if is_rest:
                        pitch, alter, sort_key = _EMPTY, None, (-1, 0, 0)
                    else:
                        pitch, alter, sort_key = _note_pitch(child)
                    acc_txt = (child.findtext("accidental") or "").strip().lower()
                    artic = _note_articulations(child, config)
                    slur = _note_slur_and_tie(child, config)
                    tie_break = (rhythm, pitch, acc_txt, artic, slur)
                    staff_events[st_num].append(
                        (
                            note_onset,
                            note_zsub,
                            prio,
                            sub_order,
                            sort_key,
                            tie_break,
                            "note",
                            (child, pitch, alter, rhythm, artic, slur),
                        )
                    )

                elif tag == "backup":
                    _has_dur, dur = _parse_dur(child)
                    cursor = max(Fraction(0), cursor - Fraction(dur, divisions))
                    zero_sub = 0

                elif tag == "forward":
                    _has_dur, dur = _parse_dur(child)
                    cursor += Fraction(dur, divisions)
                    zero_sub = 0

                elif tag == "barline":
                    if not config.notes_and_rests_only and not config.ignore_barlines:
                        btok = _barline_token(child)
                        if btok is not None:
                            loc = (child.get("location") or "right").strip().lower()
                            if loc == "left":
                                seq_idx += 1
                                for s in staff_tokens:
                                    staff_events[s].append(
                                        (Fraction(0), 0, 0, seq_idx, (0, 0, 0), (), "token", btok)
                                    )
                            elif loc == "middle":
                                seq_idx += 1
                                for s in staff_tokens:
                                    staff_events[s].append(
                                        (cursor, zero_sub, 1, seq_idx, (0, 0, 0), (), "token", btok)
                                    )
                            else:
                                trailing_barlines.append(btok)

            for s in range(1, declared_staves + 1):
                events_s = staff_events[s]
                events_s.sort(key=lambda item: item[:6])
                for _onset, _zsub, _prio, _sub, _skey, _tb, kind, payload in events_s:
                    if kind == "key":
                        fifths, alters = payload
                        key_alters[s] = dict(alters)
                        if not config.notes_and_rests_only and not config.ignore_structural:
                            staff_tokens[s].append(MusicalToken(rhythm=f"key:{fifths:+d}"))
                    elif kind == "token":
                        staff_tokens[s].append(payload)
                    elif kind == "note":
                        child, pitch, alter, rhythm, artic, slur = payload
                        lift = _note_lift(
                            child,
                            pitch=pitch,
                            alter=alter,
                            key_alters=key_alters[s],
                            measure_alters=measure_alters[s],
                            normalize_key_accidentals=config.normalize_key_accidentals,
                            infer_missing_alter=config.infer_missing_alter,
                        )
                        staff_tokens[s].append(
                            MusicalToken(
                                rhythm=rhythm,
                                pitch=pitch,
                                lift=lift,
                                articulation=artic,
                                slur=slur,
                            )
                        )
                if not config.notes_and_rests_only and not config.ignore_barlines:
                    for btok in trailing_barlines:
                        staff_tokens[s].append(btok)
                    staff_tokens[s].append(MusicalToken(rhythm="barline"))

        for s in range(1, declared_staves + 1):
            label = f"{part_id}:S{s}" if declared_staves > 1 else part_id
            result.append((label, staff_tokens[s]))

    return result


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Compute exact Levenshtein edit distance between two sequences."""
    if _editdistance is not None:  # pragma: no cover - optional accelerator
        return int(_editdistance.eval(seq_a, seq_b))
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        seq_a, seq_b = seq_b, seq_a
        n, m = m, n
    prev = list(range(m + 1))
    for i, a_val in enumerate(seq_a, start=1):
        curr = [i] + [0] * m
        for j, b_val in enumerate(seq_b, start=1):
            cost = 0 if a_val == b_val else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def align_tokens(
    staff_label: str,
    expected: Sequence[MusicalToken],
    actual: Sequence[MusicalToken],
    *,
    dp_cell_limit: int = 600_000,
) -> list[TokenEvent]:
    """Align two MusicalToken sequences into match/delete/insert/substitute events."""
    _dist, events = _align_with_distance(
        staff_label, expected, actual, dp_cell_limit=dp_cell_limit
    )
    return events


def _align_with_distance(
    staff_label: str,
    expected: Sequence[MusicalToken],
    actual: Sequence[MusicalToken],
    *,
    dp_cell_limit: int = 600_000,
) -> tuple[int, list[TokenEvent]]:
    """Compute edit distance and token alignment in a single pass."""
    n, m = len(expected), len(actual)
    events: list[TokenEvent] = []

    def _emit(ev_type: str, exp: MusicalToken | None, act: MusicalToken | None) -> None:
        events.append(
            TokenEvent(
                staff=staff_label,
                event_type=ev_type,
                exp_rhythm=exp.rhythm if exp is not None else None,
                exp_pitch=exp.pitch if exp is not None else None,
                exp_lift=exp.lift if exp is not None else None,
                exp_articulation=exp.articulation if exp is not None else None,
                exp_slur=exp.slur if exp is not None else None,
                act_rhythm=act.rhythm if act is not None else None,
                act_pitch=act.pitch if act is not None else None,
                act_lift=act.lift if act is not None else None,
                act_articulation=act.articulation if act is not None else None,
                act_slur=act.slur if act is not None else None,
            )
        )

    if n * m <= dp_cell_limit:
        # Exact Levenshtein backtrace for optimal token alignment and exact distance.
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0] = i
        for j in range(1, m + 1):
            dp[0][j] = j
        for i in range(1, n + 1):
            e_tok = expected[i - 1]
            row = dp[i]
            prev_row = dp[i - 1]
            for j in range(1, m + 1):
                cost = 0 if e_tok == actual[j - 1] else 1
                row[j] = min(prev_row[j] + 1, row[j - 1] + 1, prev_row[j - 1] + cost)
        ops: list[tuple[str, MusicalToken | None, MusicalToken | None]] = []
        i, j = n, m
        while i > 0 or j > 0:
            if i > 0 and j > 0 and expected[i - 1] == actual[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
                ops.append(("match", expected[i - 1], actual[j - 1]))
                i -= 1
                j -= 1
            elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
                ops.append(("substitute", expected[i - 1], actual[j - 1]))
                i -= 1
                j -= 1
            elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
                ops.append(("delete", expected[i - 1], None))
                i -= 1
            else:
                ops.append(("insert", None, actual[j - 1]))
                j -= 1
        for ev_type, exp, act in reversed(ops):
            _emit(ev_type, exp, act)
        return dp[n][m], events

    # Fast fallback for very long multi-page scores; distance matches emitted edits.
    matcher = difflib.SequenceMatcher(a=expected, b=actual, autojunk=False)
    edits = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                _emit("match", expected[i1 + k], actual[j1 + k])
        elif tag == "delete":
            for i in range(i1, i2):
                _emit("delete", expected[i], None)
                edits += 1
        elif tag == "insert":
            for j in range(j1, j2):
                _emit("insert", None, actual[j])
                edits += 1
        elif tag == "replace":
            shared = min(i2 - i1, j2 - j1)
            for k in range(shared):
                _emit("substitute", expected[i1 + k], actual[j1 + k])
                edits += 1
            for i in range(i1 + shared, i2):
                _emit("delete", expected[i], None)
                edits += 1
            for j in range(j1 + shared, j2):
                _emit("insert", None, actual[j])
                edits += 1
    return edits, events


def _component_ned(
    expected_streams: Sequence[Sequence[MusicalToken]],
    actual_streams: Sequence[Sequence[MusicalToken]],
    field: str,
) -> float:
    total_dist = 0
    total_len = 0
    n_streams = max(len(expected_streams), len(actual_streams))
    for idx in range(n_streams):
        exp = expected_streams[idx] if idx < len(expected_streams) else ()
        act = actual_streams[idx] if idx < len(actual_streams) else ()
        exp_vals = [getattr(t, field) for t in exp if getattr(t, field) != _EMPTY]
        act_vals = [getattr(t, field) for t in act if getattr(t, field) != _EMPTY]
        total_dist += levenshtein_distance(exp_vals, act_vals)
        total_len += len(exp_vals) + len(act_vals)
    return total_dist / total_len if total_len > 0 else 0.0


def score_musicxml(
    expected_xml: str | bytes | Path | ET.Element,
    actual_xml: str | bytes | Path | ET.Element,
    config: ScoreConfig = ScoreConfig(),
) -> tuple[NedResult, list[TokenEvent]]:
    """Compute OMR-NED and token alignment events between two MusicXML scores."""
    exp_staffs = musicxml_to_staff_tokens(expected_xml, config=config)
    act_staffs = musicxml_to_staff_tokens(actual_xml, config=config)

    n_staffs = max(len(exp_staffs), len(act_staffs))
    total_dist = 0
    total_exp = 0
    total_act = 0
    all_events: list[TokenEvent] = []

    exp_lists: list[list[MusicalToken]] = []
    act_lists: list[list[MusicalToken]] = []

    for idx in range(n_staffs):
        exp_label, exp_toks = exp_staffs[idx] if idx < len(exp_staffs) else (f"S{idx + 1}", [])
        act_label, act_toks = act_staffs[idx] if idx < len(act_staffs) else (exp_label, [])
        label = exp_label if idx < len(exp_staffs) else act_label
        exp_lists.append(exp_toks)
        act_lists.append(act_toks)

        dist, staff_events = _align_with_distance(label, exp_toks, act_toks)
        total_dist += dist
        total_exp += len(exp_toks)
        total_act += len(act_toks)
        all_events.extend(staff_events)

    denom = total_exp + total_act
    overall_ned = total_dist / denom if denom > 0 else 0.0
    result = NedResult(
        ned=overall_ned,
        distance=total_dist,
        expected_len=total_exp,
        actual_len=total_act,
        rhythm_ned=_component_ned(exp_lists, act_lists, "rhythm"),
        pitch_ned=_component_ned(exp_lists, act_lists, "pitch"),
        lift_ned=_component_ned(exp_lists, act_lists, "lift"),
        articulation_ned=_component_ned(exp_lists, act_lists, "articulation"),
        slur_ned=_component_ned(exp_lists, act_lists, "slur"),
    )
    log.debug(
        "OMR-NED=%.2f%% (dist=%d, ref=%d, pred=%d, rhythm=%.2f%%, pitch=%.2f%%, lift=%.2f%%)",
        result.ned * 100.0,
        result.distance,
        result.expected_len,
        result.actual_len,
        result.rhythm_ned * 100.0,
        result.pitch_ned * 100.0,
        result.lift_ned * 100.0,
    )
    return result, all_events


def _format_event_side(event: TokenEvent, prefix: str) -> str:
    parts = [event[f"{prefix}_rhythm"] or _EMPTY]  # type: ignore[literal-required]
    for field in ("pitch", "lift", "articulation", "slur"):
        val = event[f"{prefix}_{field}"]  # type: ignore[literal-required]
        if val and val != _EMPTY:
            parts.append(val)
    return " ".join(parts)


def format_token_diff(
    events: Sequence[TokenEvent],
    *,
    show_matches: bool = False,
    max_lines: int = 200,
) -> str:
    """Render human-readable side-by-side token diff (``<`` delete, ``>`` insert, ``!`` sub)."""
    col = 34
    lines: list[str] = []
    counts = {"match": 0, "delete": 0, "insert": 0, "substitute": 0}
    current_staff: str | None = None

    for ev in events:
        etype = ev["event_type"]
        counts[etype] = counts.get(etype, 0) + 1
        if etype == "match" and not show_matches:
            continue
        if len(lines) >= max_lines:
            continue
        if ev["staff"] != current_staff:
            current_staff = ev["staff"]
            lines.append(f"--- Staff {current_staff} ---")
        if etype == "match":
            lines.append(f"  {_format_event_side(ev, 'exp'):<{col}}  {_format_event_side(ev, 'act')}")
        elif etype == "delete":
            lines.append(f"< {_format_event_side(ev, 'exp'):<{col}}")
        elif etype == "insert":
            lines.append(f"  {'':<{col}}> {_format_event_side(ev, 'act')}")
        elif etype == "substitute":
            lines.append(f"! {_format_event_side(ev, 'exp'):<{col}}! {_format_event_side(ev, 'act')}")

    if len(lines) >= max_lines:
        lines.append(f"... (truncated at {max_lines} lines)")
    lines.append(
        f"Summary: {counts['match']} matches, {counts['delete']} deleted, "
        f"{counts['insert']} inserted, {counts['substitute']} substituted"
    )
    return "\n".join(lines)


def extract_mscz_musicxml(
    mscz_path: Path,
    out_dir: Path,
    musescore_exe: Path | None = None,
    timeout_s: int = 120,
) -> Path:
    """Export a ``.mscz`` ground-truth fixture to ``.musicxml`` via MuseScore 4 CLI."""
    if musescore_exe is None:
        from pdf2musescore.deps import MUSESCORE, find_tool

        found = find_tool(MUSESCORE)
        if found is None:
            raise FileNotFoundError("MuseScore 4 executable not found; cannot export .mscz ground truth")
        musescore_exe = Path(found)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_xml = out_dir / f"{mscz_path.stem}.musicxml"
    log.info("Exporting ground-truth %s -> %s via %s", mscz_path.name, out_xml.name, musescore_exe.name)
    proc = subprocess.run(
        [str(musescore_exe), "-o", str(out_xml), str(mscz_path)],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0 or not out_xml.is_file():
        raise RuntimeError(
            f"MuseScore export failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}"
        )
    return out_xml
