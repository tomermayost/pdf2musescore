"""Unit tests for tests.helpers.musicxml_eval (semantic tokenizer & OMR-NED evaluator)."""

from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.helpers.musicxml_eval import (
    MusicalToken,
    ScoreConfig,
    align_tokens,
    extract_mscz_musicxml,
    format_token_diff,
    levenshtein_distance,
    musicxml_to_staff_tokens,
    score_musicxml,
    slice_musicxml_score,
)


def _wrap_score(parts_xml: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  {parts_xml}
</score-partwise>"""


def _note(
    step: str = "C",
    octave: int = 4,
    note_type: str = "quarter",
    *,
    alter: int | None = None,
    accidental: str | None = None,
    chord: bool = False,
    dots: int = 0,
    staff: int | None = None,
    grace: bool = False,
    tuplet: tuple[int, int] | None = None,
    notations: str = "",
    tie: str | None = None,
    print_object: str | None = None,
) -> str:
    attr = f' print-object="{print_object}"' if print_object else ""
    parts = []
    if grace:
        parts.append("<grace/>")
    if chord:
        parts.append("<chord/>")
    alter_xml = f"<alter>{alter}</alter>" if alter is not None else ""
    parts.append(f"<pitch><step>{step}</step>{alter_xml}<octave>{octave}</octave></pitch>")
    if not grace:
        parts.append("<duration>4</duration>")
    if tie:
        parts.append(f'<tie type="{tie}"/>')
    parts.append(f"<type>{note_type}</type>")
    parts.extend("<dot/>" for _ in range(dots))
    if accidental:
        parts.append(f"<accidental>{accidental}</accidental>")
    if tuplet:
        parts.append(
            f"<time-modification><actual-notes>{tuplet[0]}</actual-notes>"
            f"<normal-notes>{tuplet[1]}</normal-notes></time-modification>"
        )
    if staff is not None:
        parts.append(f"<staff>{staff}</staff>")
    if notations:
        parts.append(f"<notations>{notations}</notations>")
    return f"<note{attr}>{''.join(parts)}</note>"


def test_identical_scores_yield_zero_ned() -> None:
    xml = _wrap_score(
        f"""<part id="P1"><measure number="1">
        <attributes><divisions>4</divisions><key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef></attributes>
        {_note("G", 4)}{_note("F", 4, alter=1)}{_note("E", 4)}{_note("D", 4)}
        </measure></part>"""
    )
    res, events = score_musicxml(xml, xml)
    assert res.ned == 0.0
    assert res.distance == 0
    assert res.rhythm_ned == 0.0
    assert res.pitch_ned == 0.0
    assert res.lift_ned == 0.0
    assert res.articulation_ned == 0.0
    assert res.slur_ned == 0.0
    assert all(e["event_type"] == "match" for e in events)
    assert res.to_dict()["ned"] == 0.0


def test_chord_ordering_is_canonicalized() -> None:
    xml_asc = _wrap_score(
        f"""<part id="P1"><measure number="1">
        {_note("C", 4)}{_note("E", 4, chord=True)}{_note("G", 4, chord=True)}
        </measure></part>"""
    )
    xml_desc = _wrap_score(
        f"""<part id="P1"><measure number="1">
        {_note("G", 4)}{_note("E", 4, chord=True)}{_note("C", 4, chord=True)}
        </measure></part>"""
    )
    res, _ = score_musicxml(xml_asc, xml_desc)
    assert res.ned == 0.0


def test_grand_staff_splits_into_two_streams() -> None:
    xml = _wrap_score(
        f"""<part id="P1"><measure number="1">
        <attributes><divisions>4</divisions><staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef></attributes>
        {_note("C", 5, staff=1)}
        <backup><duration>4</duration></backup>
        {_note("C", 3, staff=2)}
        </measure></part>"""
    )
    staffs = musicxml_to_staff_tokens(xml)
    assert [label for label, _ in staffs] == ["P1:S1", "P1:S2"]
    assert any(t.pitch == "C5" for t in staffs[0][1])
    assert any(t.pitch == "C3" for t in staffs[1][1])


def test_key_signature_accidental_normalization_and_missing_alter_regression() -> None:
    # Per MusicXML 4.0 spec, <alter> defines sounding pitch while <accidental> is visual-only.
    # Redundant courtesy <accidental> with the same <alter> scores 0 NED.
    xml_courtesy = _wrap_score(
        f"""<part id="P1"><measure number="1">
        <attributes><key><fifths>1</fifths></key></attributes>
        {_note("F", 4, alter=1, accidental="sharp")}
        </measure></part>"""
    )
    xml_alter_only = _wrap_score(
        f"""<part id="P1"><measure number="1">
        <attributes><key><fifths>1</fifths></key></attributes>
        {_note("F", 4, alter=1)}
        </measure></part>"""
    )
    xml_missing_alter = _wrap_score(
        f"""<part id="P1"><measure number="1">
        <attributes><key><fifths>1</fifths></key></attributes>
        {_note("F", 4)}
        </measure></part>"""
    )
    res_same, _ = score_musicxml(xml_courtesy, xml_alter_only)
    assert res_same.ned == 0.0

    # P1-1 regression test: dropping <alter> in G major produces F-natural in MuseScore and MUST score NED > 0!
    res_dropped, _ = score_musicxml(xml_alter_only, xml_missing_alter)
    assert res_dropped.ned > 0.0
    assert res_dropped.lift_ned > 0.0

    # Opt-in legacy inference mode only treats missing <alter> as inheriting key signature.
    res_lenient, _ = score_musicxml(
        xml_alter_only,
        xml_missing_alter,
        ScoreConfig(normalize_key_accidentals=True, infer_missing_alter=True),
    )
    assert res_lenient.ned == 0.0

    # Without normalization, explicit accidental differs from omitted accidental.
    res_raw, _ = score_musicxml(
        xml_courtesy, xml_missing_alter, ScoreConfig(normalize_key_accidentals=False)
    )
    assert res_raw.lift_ned > 0.0


def test_component_neds_isolate_pitch_rhythm_articulation_slur_and_lift() -> None:
    exp = _wrap_score(
        f"""<part id="P1"><measure number="1">
        {_note("C", 4, "quarter", dots=1, tuplet=(3, 2), notations='<articulations><accent/><staccato/></articulations><slur type="start"/>')}
        {_note("D", 4, "eighth", alter=1, tie="start", notations='<fermata/><slur type="stop"/>')}
        </measure></part>"""
    )
    act = _wrap_score(
        f"""<part id="P1"><measure number="1">
        {_note("E", 4, "quarter", dots=1, tuplet=(3, 2), notations='<articulations><accent/></articulations><slur type="start"/>')}
        {_note("D", 4, "eighth", alter=-1, tie="start", notations='<fermata/><slur type="stop"/>')}
        </measure></part>"""
    )
    res, events = score_musicxml(exp, act, ScoreConfig(notes_and_rests_only=True))
    assert res.rhythm_ned == 0.0
    assert res.slur_ned == 0.0
    assert res.pitch_ned > 0.0
    assert res.lift_ned > 0.0
    assert res.articulation_ned > 0.0
    assert any(e["event_type"] == "substitute" for e in events)

    # Ignoring unreliable articulation removes the staccato difference.
    res_unrel, _ = score_musicxml(
        exp, act, ScoreConfig(notes_and_rests_only=True, ignore_unreliable_articulation=True)
    )
    assert res_unrel.articulation_ned == 0.0


def test_invisible_notes_and_articulations_and_unpitched_rests_barlines() -> None:
    xml = _wrap_score(
        """<part id="P1"><measure number="1">
        <attributes><clef><sign>percussion</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef></attributes>
        <note print-object="no"><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
        <note><unpitched><display-step>E</display-step><display-octave>4</display-octave></unpitched><duration>4</duration><type>quarter</type>
          <notations><articulations><staccato print-object="no"/><accent/></articulations><arpeggiate/></notations></note>
        <note><grace/><pitch><step>G</step><octave>4</octave></pitch><type>eighth</type></note>
        <note><rest measure="yes"/><duration>16</duration></note>
        <barline location="right"><bar-style>light-heavy</bar-style><repeat direction="backward"/><ending number="1" type="stop"/></barline>
        </measure></part>"""
    )
    staffs = musicxml_to_staff_tokens(xml)
    toks = staffs[0][1]
    rhythms = [t.rhythm for t in toks]
    assert "clef:PERCUSSION2_-1" in rhythms
    assert "grace_eighth" in rhythms
    assert "rest_measure" in rhythms
    assert any(r.startswith("barline:repeat_backward+ending_stop_1") for r in rhythms)
    unpitched_tok = next(t for t in toks if t.pitch == "U:E4")
    assert unpitched_tok.articulation == "accent+arpeggiate"
    assert unpitched_tok.to_compact().startswith("note_quarter U:E4")


def test_levenshtein_and_alignment_dp_and_fallback_and_diff_formatting() -> None:
    a = [MusicalToken("note_quarter", "C4"), MusicalToken("note_quarter", "D4"), MusicalToken("note_quarter", "E4")]
    b = [MusicalToken("note_quarter", "C4"), MusicalToken("note_quarter", "F4"), MusicalToken("note_quarter", "E4"), MusicalToken("note_quarter", "G4")]
    assert levenshtein_distance(a, b) == 2
    assert levenshtein_distance([], b) == 4
    assert levenshtein_distance(a, []) == 3

    events_dp = align_tokens("P1", a, b, dp_cell_limit=100)
    events_seq = align_tokens("P1", a, b, dp_cell_limit=1)
    assert sum(1 for e in events_dp if e["event_type"] != "match") == 2
    assert sum(1 for e in events_seq if e["event_type"] != "match") == 2

    diff_txt = format_token_diff(events_dp, show_matches=True)
    assert "--- Staff P1 ---" in diff_txt
    assert "! note_quarter D4" in diff_txt
    assert "> note_quarter G4" in diff_txt
    assert "Summary:" in diff_txt


def test_mismatched_staff_counts_and_element_input_and_extract_mscz(
    monkeypatch, tmp_path: Path
) -> None:
    xml_one = ET.fromstring(_wrap_score(f'<part id="P1"><measure number="1">{_note("C", 4)}</measure></part>'))
    xml_two = _wrap_score(
        f'<part id="P1"><measure number="1">{_note("C", 4)}</measure></part>'
        f'<part id="P2"><measure number="1">{_note("G", 3)}</measure></part>'
    )
    res, _ = score_musicxml(xml_one, xml_two, ScoreConfig(notes_and_rests_only=True))
    assert res.ned == pytest.approx(1 / 3)

    # String file path is coerced cleanly just like Path
    xml_file = tmp_path / "sample.musicxml"
    xml_file.write_text(xml_two, encoding="utf-8")
    res_str_path, _ = score_musicxml(str(xml_file), xml_file)
    assert res_str_path.ned == 0.0

    # Test extract_mscz_musicxml success and failure paths with mocked subprocess
    fake_mscz = tmp_path / "demo.mscz"
    fake_mscz.write_bytes(b"PK")
    fake_ms = tmp_path / "MuseScore4.exe"
    fake_ms.write_bytes(b"MZ")

    def _ok_run(cmd, **kwargs):
        out_p = Path(cmd[cmd.index("-o") + 1])
        out_p.write_text(xml_two, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _ok_run)
    exported = extract_mscz_musicxml(fake_mscz, tmp_path / "out", musescore_exe=fake_ms)
    assert exported.is_file()

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "boom"),
    )
    with pytest.raises(RuntimeError, match="MuseScore export failed"):
        extract_mscz_musicxml(fake_mscz, tmp_path / "out2", musescore_exe=fake_ms)

    monkeypatch.setattr("pdf2musescore.deps.find_tool", MagicMock(return_value=None))
    with pytest.raises(FileNotFoundError):
        extract_mscz_musicxml(fake_mscz, tmp_path / "out3")


def test_mxl_archive_reading_and_score_slicing(tmp_path: Path) -> None:
    xml_body = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="4.0">'
        "<part-list>"
        '<score-part id="P1"><part-name>Violin 1</part-name></score-part>'
        '<score-part id="P2"><part-name>Viola</part-name></score-part>'
        "</part-list>"
        f'<part id="P1"><measure number="1">{_note("C", 5)}</measure><measure number="2">{_note("D", 5)}</measure></part>'
        f'<part id="P2"><measure number="1">{_note("A", 3)}</measure><measure number="2">{_note("B", 3)}</measure></part>'
        "</score-partwise>"
    )
    # 1. Standard MXL with META-INF/container.xml
    mxl_with_container = tmp_path / "quartet.mxl"
    with zipfile.ZipFile(mxl_with_container, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container><rootfiles><rootfile full-path="score.musicxml"/></rootfiles></container>',
        )
        zf.writestr("score.musicxml", xml_body)

    res_same, _ = score_musicxml(mxl_with_container, xml_body)
    assert res_same.ned == 0.0

    # 2. Fallback MXL without META-INF/container.xml
    mxl_fallback = tmp_path / "fallback.mxl"
    with zipfile.ZipFile(mxl_fallback, "w") as zf:
        zf.writestr("nested/work.xml", xml_body)
    res_fb, _ = score_musicxml(str(mxl_fallback), xml_body)
    assert res_fb.ned == 0.0

    # 3. Empty/non-MusicXML archive raises cleanly
    mxl_bad = tmp_path / "bad.mxl"
    with zipfile.ZipFile(mxl_bad, "w") as zf:
        zf.writestr("META-INF/container.xml", "<container/>")
        zf.writestr("readme.txt", "no xml")
    with pytest.raises(ValueError, match="No MusicXML entry"):
        musicxml_to_staff_tokens(mxl_bad)

    # 4. Slicing by part_indices and 1-based measure_range (also cleans leftover <part-group>)
    xml_grouped = xml_body.replace(
        "<part-list>",
        '<part-list><part-group type="start" number="1"/>',
    ).replace(
        "</part-list>",
        '<part-group type="stop" number="1"/></part-list>',
    )
    sliced = slice_musicxml_score(xml_grouped, part_indices=[1], measure_range=(1, 1))
    assert [p.get("id") for p in sliced.findall("part")] == ["P2"]
    assert [sp.get("id") for sp in sliced.findall("./part-list/score-part")] == ["P2"]
    assert sliced.findall("./part-list/part-group") == []
    assert len(sliced.findall("./part/measure")) == 1
    assert sliced.findtext("./part/measure/note/pitch/step") == "A"

    # 5. Slicing input validation
    with pytest.raises(ValueError, match="must not be empty"):
        slice_musicxml_score(mxl_with_container, part_indices=[])
    with pytest.raises(ValueError, match="out of range"):
        slice_musicxml_score(mxl_with_container, part_indices=[9])
    with pytest.raises(ValueError, match="must start at 1"):
        slice_musicxml_score(mxl_with_container, measure_range=(2, 3))
    with pytest.raises(ValueError, match="end < start"):
        slice_musicxml_score(mxl_with_container, measure_range=(1, 0))


def test_multivoice_backup_forward_chronological_onset_ordering() -> None:
    # Beat-by-beat <backup> interleaving vs full-measure voice-by-voice <backup>
    # must produce identical chronological token streams and OMR-NED == 0.0,
    # including intra-measure accidental inference, <forward>, grace notes,
    # hidden rhythmic notes (print-object="no"), and left/right barlines.
    xml_interleaved = _wrap_score(
        """<part id="P1"><measure number="1">
        <barline location="left"><repeat direction="forward"/></barline>
        <attributes><divisions>4</divisions><key><fifths>0</fifths></key></attributes>
        <note><grace/><pitch><step>B</step><octave>4</octave></pitch><type>eighth</type></note>
        <note><pitch><step>F</step><octave>4</octave><alter>1</alter></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>sharp</accidental></note>
        <backup><duration>4</duration></backup>
        <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><type>quarter</type></note>
        <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
        <backup><duration>4</duration></backup>
        <note print-object="no"><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><type>quarter</type></note>
        <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
        <barline location="right"><repeat direction="backward"/></barline>
        </measure></part>"""
    )
    xml_voice_at_a_time = _wrap_score(
        """<part id="P1"><measure number="1">
        <barline location="left"><repeat direction="forward"/></barline>
        <attributes><divisions>4</divisions><key><fifths>0</fifths></key></attributes>
        <note><grace/><pitch><step>B</step><octave>4</octave></pitch><type>eighth</type></note>
        <note><pitch><step>F</step><octave>4</octave><alter>1</alter></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental>sharp</accidental></note>
        <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
        <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
        <backup><duration>12</duration></backup>
        <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><type>quarter</type></note>
        <forward><duration>4</duration></forward>
        <barline location="right"><repeat direction="backward"/></barline>
        </measure></part>"""
    )
    res, _ = score_musicxml(xml_interleaved, xml_voice_at_a_time)
    assert res.ned == 0.0

    # Chronological accidental tracking with infer_missing_alter=True also matches:
    # Voice 1 sets F#4 at beat 1, so beat 2 F4 without <alter> inherits sharp.
    res_infer, _ = score_musicxml(
        xml_interleaved,
        xml_voice_at_a_time,
        ScoreConfig(infer_missing_alter=True),
    )
    assert res_infer.ned == 0.0
    toks = musicxml_to_staff_tokens(
        xml_voice_at_a_time, ScoreConfig(infer_missing_alter=True)
    )[0][1]
    f4_beat2 = [t for t in toks if t.pitch == "F4"]
    assert len(f4_beat2) == 2
    assert f4_beat2[0].lift == "sharp"
    assert f4_beat2[1].lift == "sharp"
    assert toks[0].rhythm == "barline:repeat_forward"
    assert toks[-2].rhythm == "barline:repeat_backward"
    assert toks[-1].rhythm == "barline"
