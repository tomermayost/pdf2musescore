"""Semantic round-trip and structural invariant tests for MusicXML & Full Score pipelines.

Inspired by upstream ``liebharc/homr``'s ``test_music_xml_round_trip.py``,
``test_relieur.py``, and ``test_music_xml_generator.py``. Ensures deterministic
sanitization, multi-page merging, transposition, and Full Score alignment never
silently drop valid notes, corrupt pitches/rhythms, or lose state transitions.
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

import pytest

from pdf2musescore.fullscore.align import (
    align_page_score,
    dedup_boundary_attributes,
    verify_fullscore_invariants,
)
from pdf2musescore.musicxml import (
    merge_scores,
    sanitize_orphan_grace_notes,
    sanitize_score,
    transpose_score,
)
from pdf2musescore.xml_common import new_boundary_attr_state
from tests.helpers.musicxml_eval import ScoreConfig, score_musicxml


def _make_score(
    measures_xml: str,
    *,
    part_id: str = "P1",
    part_name: str = "Piano",
    extra_parts: str = "",
) -> ET.Element:
    extra_list = ""
    if extra_parts:
        extra_list = '<score-part id="P2"><part-name>Violin</part-name></score-part>'
    return ET.fromstring(
        f"""<score-partwise version="4.0">
        <part-list>
          <score-part id="{part_id}"><part-name>{part_name}</part-name></score-part>
          {extra_list}
        </part-list>
        <part id="{part_id}">{measures_xml}</part>
        {extra_parts}
        </score-partwise>"""
    )


def _qnote(
    step: str,
    octave: int,
    *,
    dur: int = 4,
    note_type: str = "quarter",
    alter: int | None = None,
    voice: int = 1,
    staff: int | None = None,
    chord: bool = False,
    extra: str = "",
) -> str:
    alt = f"<alter>{alter}</alter>" if alter is not None else ""
    st = f"<staff>{staff}</staff>" if staff is not None else ""
    ch = "<chord/>" if chord else ""
    return (
        f"<note>{ch}<pitch><step>{step}</step>{alt}<octave>{octave}</octave></pitch>"
        f"<duration>{dur}</duration><voice>{voice}</voice><type>{note_type}</type>{st}{extra}</note>"
    )


@pytest.mark.parametrize(
    "case_name,measures_xml",
    [
        (
            "single_staff_tied_across_barline",
            f"""<measure number="1">
              <attributes><divisions>4</divisions><key><fifths>1</fifths></key>
              <time><beats>4</beats><beat-type>4</beat-type></time>
              <clef><sign>G</sign><line>2</line></clef></attributes>
              {_qnote("G", 4)}{_qnote("A", 4)}{_qnote("B", 4)}
              {_qnote("F", 4, alter=1, extra='<tie type="start"/><notations><tied type="start"/></notations>')}
            </measure>
            <measure number="2">
              {_qnote("F", 4, alter=1, extra='<tie type="stop"/><notations><tied type="stop"/></notations>')}
              {_qnote("E", 4)}{_qnote("D", 4)}{_qnote("G", 4)}
            </measure>""",
        ),
        (
            "grand_staff_polyphonic_chords",
            f"""<measure number="1">
              <attributes><divisions>4</divisions><staves>2</staves>
              <time><beats>4</beats><beat-type>4</beat-type></time>
              <clef number="1"><sign>G</sign><line>2</line></clef>
              <clef number="2"><sign>F</sign><line>4</line></clef></attributes>
              {_qnote("C", 5, dur=8, note_type="half", staff=1)}
              {_qnote("E", 5, dur=8, note_type="half", staff=1, chord=True)}
              {_qnote("D", 5, dur=8, note_type="half", staff=1)}
              <backup><duration>16</duration></backup>
              {_qnote("C", 3, dur=16, note_type="whole", voice=5, staff=2)}
            </measure>""",
        ),
        (
            "valid_3_2_triplet_and_grace_note",
            f"""<measure number="1">
              <attributes><divisions>6</divisions>
              <time><beats>2</beats><beat-type>4</beat-type></time>
              <clef><sign>G</sign><line>2</line></clef></attributes>
              <note><grace slash="yes"/><pitch><step>B</step><octave>4</octave></pitch><voice>1</voice><type>eighth</type></note>
              {_qnote("C", 5, dur=2, note_type="eighth", extra='<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start"/></notations>')}
              {_qnote("D", 5, dur=2, note_type="eighth", extra='<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>')}
              {_qnote("E", 5, dur=2, note_type="eighth", extra='<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="stop"/></notations>')}
              {_qnote("F", 5, dur=6, note_type="quarter")}
            </measure>""",
        ),
        (
            "repeat_and_volta_endings",
            f"""<measure number="1">
              <barline location="left"><bar-style>heavy-light</bar-style><repeat direction="forward"/></barline>
              <attributes><divisions>4</divisions><time><beats>2</beats><beat-type>4</beat-type></time>
              <clef><sign>G</sign><line>2</line></clef></attributes>
              {_qnote("C", 4)}{_qnote("D", 4)}
            </measure>
            <measure number="2">
              <barline location="left"><ending number="1" type="start"/></barline>
              {_qnote("E", 4)}{_qnote("F", 4)}
              <barline location="right"><bar-style>light-heavy</bar-style><ending number="1" type="stop"/><repeat direction="backward"/></barline>
            </measure>""",
        ),
        (
            "single_note_tremolo",
            f"""<measure number="1">
              <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time>
              <clef><sign>F</sign><line>4</line></clef></attributes>
              {_qnote("C", 3, dur=16, note_type="whole", extra='<notations><ornaments><tremolo type="single">3</tremolo></ornaments></notations>')}
            </measure>""",
        ),
    ],
)
def test_sanitize_score_preserves_valid_music_semantically(
    case_name: str, measures_xml: str
) -> None:
    """Valid MusicXML must survive sanitize_score with 0.00% OMR-NED on notes/rests."""
    original = _make_score(measures_xml)
    sanitized = sanitize_score(copy.deepcopy(original))
    res, _ = score_musicxml(original, sanitized, ScoreConfig(notes_and_rests_only=True))
    assert res.ned == 0.0, f"{case_name} changed semantically: {res}"


def test_transpose_round_trip_returns_exact_zero_ned() -> None:
    """Transposing +2 semitones then -2 semitones must preserve pitch/rhythm/lift with 0 NED."""
    original = _make_score(
        f"""<measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
          <time><beats>4</beats><beat-type>4</beat-type></time>
          <clef><sign>G</sign><line>2</line></clef></attributes>
          {_qnote("C", 4)}{_qnote("E", 4)}{_qnote("G", 4)}{_qnote("B", 4)}
        </measure>"""
    )
    up = transpose_score(copy.deepcopy(original), 2)
    res_up, _ = score_musicxml(original, up, ScoreConfig(notes_and_rests_only=True))
    assert res_up.pitch_ned > 0.0

    back = transpose_score(up, -2)
    res_back, _ = score_musicxml(original, back, ScoreConfig(notes_and_rests_only=True))
    assert res_back.ned == 0.0


def test_merge_scores_preserves_all_pages_notes_and_attribute_transitions() -> None:
    """homr test_relieur pattern: multi-page merge preserves all notes and key/time changes."""
    p1 = _make_score(
        f"""<measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
          <time><beats>4</beats><beat-type>4</beat-type></time>
          <clef><sign>G</sign><line>2</line></clef></attributes>
          {_qnote("C", 4)}{_qnote("D", 4)}{_qnote("E", 4)}{_qnote("F", 4)}
        </measure>"""
    )
    p2 = _make_score(
        f"""<measure number="1">
          <attributes><divisions>8</divisions><key><fifths>2</fifths></key>
          <time><beats>3</beats><beat-type>4</beat-type></time></attributes>
          {_qnote("F", 4, dur=8, alter=1)}{_qnote("G", 4, dur=8)}{_qnote("A", 4, dur=8)}
        </measure>"""
    )
    p3 = _make_score(
        f"""<measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
          <time><beats>4</beats><beat-type>4</beat-type></time></attributes>
          {_qnote("G", 4)}{_qnote("A", 4)}{_qnote("B", 4)}{_qnote("C", 5)}
        </measure>"""
    )
    merged = merge_scores([p1, p2, p3])
    measures = merged.findall("./part/measure")
    assert [m.get("number") for m in measures] == ["1", "2", "3"]
    # Page 3 reverted divisions=4 and fifths=0 — both must remain intact!
    assert measures[1].findtext("./attributes/divisions") == "8"
    assert measures[2].findtext("./attributes/divisions") == "4"
    assert measures[1].findtext("./attributes/key/fifths") == "2"
    assert measures[2].findtext("./attributes/key/fifths") == "0"

    expected_combined = _make_score(
        "".join(ET.tostring(m, encoding="unicode") for r in (p1, p2, p3) for m in r.findall("./part/measure"))
    )
    res, _ = score_musicxml(expected_combined, merged, ScoreConfig(notes_and_rests_only=True))
    assert res.ned == 0.0


def test_dedup_boundary_attributes_keeps_reverted_divisions_key_time_clef() -> None:
    """homr test_relieur pattern: state reverting back to page 1's value must NOT be stripped."""
    m1 = ET.fromstring(
        """<measure number="1"><attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        </attributes></measure>"""
    )
    m2 = ET.fromstring(
        """<measure number="2"><attributes>
        <divisions>12</divisions><key><fifths>-2</fifths></key>
        <time><beats>3</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
        </attributes></measure>"""
    )
    m3 = ET.fromstring(
        """<measure number="3"><attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        </attributes></measure>"""
    )
    m4_same = copy.deepcopy(m3)
    m4_same.set("number", "4")

    state = new_boundary_attr_state()
    assert dedup_boundary_attributes(m1, False, state) == 0
    assert dedup_boundary_attributes(m2, True, state) == 0
    assert dedup_boundary_attributes(m3, True, state) == 0
    assert m3.findtext("./attributes/divisions") == "4"
    assert m3.findtext("./attributes/key/fifths") == "0"
    assert m3.findtext("./attributes/time/beats") == "4"
    assert m3.findtext("./attributes/clef/sign") == "G"

    # Unchanged on next page boundary -> all 4 stripped cleanly.
    assert dedup_boundary_attributes(m4_same, True, state) == 4
    assert m4_same.find("attributes") is None


def test_sanitize_score_preserves_single_tremolo_under_full_articulation_ned() -> None:
    """Single-note tremolos must survive sanitize_score intact with 0.00% articulation NED and exact XML."""
    original = _make_score(
        f"""<measure number="1">
          <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time>
          <clef><sign>F</sign><line>4</line></clef></attributes>
          {_qnote("C", 3, dur=16, note_type="whole", extra='<notations><ornaments><tremolo type="single">3</tremolo></ornaments></notations>')}
        </measure>"""
    )
    sanitized = sanitize_score(copy.deepcopy(original))
    res, _ = score_musicxml(
        original,
        sanitized,
        ScoreConfig(notes_and_rests_only=True, ignore_articulation=False),
    )
    assert res.ned == 0.0
    trems = sanitized.findall(".//tremolo")
    assert len(trems) == 1
    assert trems[0].get("type") == "single"
    assert trems[0].text == "3"


def test_orphan_grace_removed_while_attached_grace_preserved() -> None:
    score = _make_score(
        f"""<measure number="1">
          <attributes><divisions>4</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>
          <note><grace/><pitch><step>B</step><octave>4</octave></pitch><voice>1</voice><type>eighth</type></note>
          {_qnote("C", 5)}{_qnote("D", 5)}
        </measure>
        <measure number="2">
          <note><grace/><pitch><step>E</step><octave>5</octave></pitch><voice>1</voice><type>eighth</type></note>
        </measure>"""
    )
    cleaned = sanitize_orphan_grace_notes(copy.deepcopy(score))
    graces = [n for n in cleaned.findall(".//note") if n.find("grace") is not None]
    assert len(graces) == 1
    assert graces[0].findtext("./pitch/step") == "B"
    # Measure 2 should have received a whole-measure rest after removing the orphan grace.
    m2 = cleaned.findall("./part/measure")[1]
    assert m2.find("./note/rest") is not None


def test_fullscore_align_preserves_valid_ensemble_music_and_passes_invariants() -> None:
    """align_page_score on a well-formed 2-part page preserves notes with 0 NED & valid invariants."""
    p2_xml = f"""<part id="P2">
      <measure number="1">
        <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef></attributes>
        {_qnote("E", 5)}{_qnote("F", 5)}{_qnote("G", 5)}{_qnote("A", 5)}
      </measure>
      <measure number="2">
        {_qnote("G", 5)}{_qnote("F", 5)}{_qnote("E", 5)}{_qnote("D", 5)}
      </measure>
    </part>"""
    score = _make_score(
        f"""<measure number="1">
          <attributes><divisions>4</divisions><key><fifths>0</fifths></key>
          <time><beats>4</beats><beat-type>4</beat-type></time>
          <clef><sign>G</sign><line>2</line></clef></attributes>
          {_qnote("C", 4)}{_qnote("D", 4)}{_qnote("E", 4)}{_qnote("F", 4)}
        </measure>
        <measure number="2">
          {_qnote("E", 4)}{_qnote("D", 4)}{_qnote("C", 4)}{_qnote("B", 3)}
        </measure>""",
        extra_parts=p2_xml,
    )
    aligned, ts = align_page_score(copy.deepcopy(score), page_num=1)
    assert ts == ("4", "4")
    stats = verify_fullscore_invariants(aligned)
    assert stats["parts"] == 2
    assert stats["measures"] == 2
    res, _ = score_musicxml(score, aligned, ScoreConfig(notes_and_rests_only=True))
    assert res.ned == 0.0
